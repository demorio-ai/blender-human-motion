"""Non-cyclic, multi-support studies. Coordinates in body heights from the floor.
All authored curves are animation choices, not human joint limits.
"""
import json,math
from typing import NamedTuple
import numpy as np
from mathutils import Vector
from rig import Pose,SIDES,IDENTITY,rotate,alignment,solve_limb,unit,clamp
from standing import upright
from controls import fingers
from contact import transform,coords
from stride import ease,periodic_curves


def weight(t,a,b):
    return ease(t,a,b) if b>a else float(t>=b)

def lead(t,a,b,c,d):
    return weight(t,a,b)*(1-weight(t,c,d))


def release_clearance(t,finish,path,normal,depth):
    """Relax after leaving a box face. Positions and depth are in body heights."""
    if t<=finish:return 0.
    ref=Vector(channels(finish,path))
    pos=Vector(channels(t,path))
    outward=unit(Vector(normal)).dot(pos-ref)
    # A hand may retreat around the near corner as the lateral gap closes.
    # Only count motion beyond the rim with room for the free fingers.
    retreat=max(0.,min(ref.y-pos.y,-pos.y-depth*.5-.055))
    clearance=math.hypot(max(0.,outward),retreat)
    return weight(clearance,.004,.024)


def release_weight(t,finish,path,normal,depth):
    return weight(t,finish+.11,finish+.46)*release_clearance(t,finish,path,normal,depth)


def relax_curl(digit,fitted,mix,elapsed,clearance,small):
    # Give each finger time to unfurl and recover a resting curve. Use elapsed
    # seconds directly. Easing an already eased release squeezes the whole
    # recovery into a few frames. This is an acting choice, not a joint limit.
    rank=("pinky","ring","middle","index").index(digit)
    delay=.039*rank
    opening=fitted*(.8+.2*mix)
    rest=((.163,.143,.122,.105) if small else (.265,.215,.175,.125))[rank]*(1. if small else .94)
    amount=clearance*weight(elapsed,.095+delay,.57+delay)
    return opening+(rest-opening)*amount


def unfurl_curl(digit,fitted,elapsed,clearance,small):
    """Let the index uncurl first. Recover from the little finger once clear."""
    rank=("index","middle","ring","pinky").index(digit)
    # The two bundled hands have different fitted grips and resting shapes.
    # Timings are in seconds, independent of the animation's frame rate.
    keep=((.22,.44,.63,.90) if small else (.14,.62,.83,.95))[rank]
    duration=.28 if small else .235
    slack=weight(elapsed,rank*.016,duration+rank*.016)
    loose=fitted*(1.-slack*(1.-keep))
    rest=((.105,.122,.143,.163) if small else (.125,.175,.215,.265))[rank]*(1. if small else .94)
    delay=.034*(3-rank)
    relax=clearance*weight(elapsed,.2+delay,.62+delay)
    return loose+(rest-loose)*relax


class ReleaseProfile(NamedTuple):
    """Acting parameters for a fitted white hand. Times are seconds from set-down release."""
    keep: tuple
    unfold: float
    recovery: tuple
    stagger: float
    thumb: float
    opposition: tuple
    dip: float
    fan: float
    fan_duration: float


# The two meshes have different finger lengths, bind poses and fitted curls.
# Preserve the fitted grip at zero and the original track's end pose.
WIDE_HAND=ReleaseProfile(keep=(.29,.81,.975,1.),unfold=.270,recovery=(.069,.548),
    stagger=.053,thumb=.404,opposition=(.032,.380),dip=17.,fan=1.04,fan_duration=.328)
SMALL_HAND=ReleaseProfile(keep=(.29,.60,.84,1.),unfold=.320,recovery=(.059,.534),
    stagger=.050,thumb=.324,opposition=(.022,.340),dip=16.,fan=.95,fan_duration=.308)


def gradual_curl(digit,fitted,t,room,profile,small):
    # The index opens first. Start softening the outside fingers before the
    # index finishes, so the hand never pauses in a single flat pose.
    rank=("index","middle","ring","pinky").index(digit)
    delay=.016*rank
    slack=weight(t,delay,profile.unfold+delay)
    loose=fitted*(1.-slack*(1.-profile.keep[rank]))
    rest=((.107,.126,.149,.176) if small else (.118,.151,.188,.23))[rank]
    lag=profile.stagger*(3-rank)
    start,end=profile.recovery
    return loose+(rest-loose)*room*weight(t,start+lag,end+lag)


def free_thumb(p,s,thumb,elapsed,weight_on_hand):
    """Briefly move away from the index, then settle before the arm drops."""
    from controls import tip
    pad=tip(p,"thumb",s)
    axis=(pad-p.point(thumb)).cross(pad-tip(p,"index",s))
    if axis.length>1e-8:
        offset=3.2*lead(elapsed,0.,.233,.233+.010,.479)*weight_on_hand
        p.set_delta(thumb,rotate(axis,offset)@p.delta(thumb))


class Timeline:
    """Sample dimensionless controls. Every target is solved on the destination rig."""
    def __init__(self,r,data):
        self.b=Body(r)
        if not self.b.bundled and any(tr.get("relax_fingers")=="soft" for tr in data.get("tracks",{}).values()):
            raise ValueError("soft は同梱の白い人形の箱の握りに合わせた設定です")
        self.r=r
        self.data=data
        self.height=data.get("height",0.)
        self.end=data["seconds"]
        self.anchors=data.get("anchors",[])
        self.bounds={}
        self.objects={}
        self.object_keys={}
        self.fit={}
        self.flat={}
        self.grasps={c["part"]:dict(curls={"thumb":.025},yaw=-.046,offset=[0.,0.,0.])
                     for c in data.get("contacts",[]) if c.get("grasp")=="box-side"}
        profiles=data.get("profiles",[{}])
        self.profile=profiles[-1 if self.b.small else 0]
        for interval in self.anchors:
            for t in interval[:2]:
                p=self.shape(t)
                self.bounds[t]=self.com(p)+self.anchor(p,interval)
        self.setup_objects()

    def world(self,v):
        return self.r.obj.matrix_world@self.b.point(*v)

    def direction(self,v):
        return (self.r.obj.matrix_world.to_3x3()@self.r.vec(*v)).normalized()

    def position(self,k,t):
        return Vector(channels(t,self.data["objects"][k]["path"])) if k else Vector((0,0,0))

    def setup_objects(self):
        import bpy
        for k,spec in self.data.get("objects",{}).items():
            if "bind" in spec:
                obj=bpy.context.scene.objects.get(spec["bind"])
                if not obj or obj.type!="MESH" or obj.find_armature() or obj.parent or obj.constraints or obj.animation_data:
                    raise ValueError("対象には親、制御、アニメーションのない独立したメッシュを指定してください")
                if len(spec["path"])!=1:raise ValueError("既存の対象は静止物のみ。動かす場合は複製用の箱を指定します")
                center=obj.matrix_world.translation
                relative=(self.r.obj.matrix_world.inverted()@center-self.b.origin)/self.b.h
                spec["path"]=[[0,*[axis.dot(relative) for axis in (self.r.left,self.r.front,self.r.up)]]]
                self.objects[k]=obj
                continue
            bpy.ops.mesh.primitive_cube_add(size=1,location=self.world(self.position(k,0)))
            obj=bpy.context.object
            obj.name="Motion · "+k
            obj.rotation_euler=self.direction((0,1,0)).to_track_quat("-Y","Z").to_euler()
            obj.scale=Vector(spec["size"])*self.b.scale
            mat=bpy.data.materials.new(obj.name)
            mat.diffuse_color=(*spec.get("color",[.078,.28,.33]),1)
            mat.use_nodes=True
            mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=mat.diffuse_color
            obj.data.materials.append(mat)
            self.objects[k]=obj
            if len(spec["path"])>1:self.object_keys[k]=obj

    def com(self,p):
        from audit import measure_com
        point=measure_com(self.r,p)
        if point is None:raise ValueError("空中区間の重心に必要な骨が不足しています")
        return (point-self.b.origin)/self.b.h

    def anchor(self,p,interval):
        _,_,part,y,z,alt=interval
        b,r=self.b,self.r
        z=alt if b.small else z
        joint="foot." if part=="feet" else "hand."
        center=(b.pos(p,joint+"L")+b.pos(p,joint+"R"))*.5
        if part=="feet":
            foot=p.delta("foot.R")
            pitch=math.degrees(math.atan2(-(foot@r.front).dot(r.up),(foot@r.front).dot(r.front)))
            y+=float(np.interp(pitch,range(81),b.roll["R"]))
            z+=b.sole("R",foot)
        return r.vec(0,y-center.dot(r.front),z+self.height-center.dot(r.up))

    def brace(self,p,s,desc,amount):
        r,b=self.r,self.b
        x,y,z=desc["point"]
        hand,rot=desc["palm"]
        if b.small and "alternate" in desc:z,hand,rot=desc["alternate"]
        joints=tuple(k+"."+s for k in ("upper_arm","forearm","hand"))
        start,elbow,wrist=(p.point(k) for k in joints)
        target=b.point(x,y,self.height+z)
        pole=unit(elbow-(start+wrist)*.5).lerp(r.vec(*desc["pole"]),1-(1-amount)**3)
        self.solve_arm(p,s,wrist.lerp(target,amount),pole)
        return hand,rot

    def solve_arm(self,p,s,target,pole):
        r=self.r
        joints=tuple(k+"."+s for k in ("upper_arm","forearm","hand"))
        original=[p.delta(k) for k in joints[:2]]
        error=solve_limb(p,joints,target,pole,r.front)
        solved=[p.delta(k) for k in joints[:2]]
        for i,q in enumerate(original):
            a,c=joints[i:i+2]
            v=r.point(c)-r.point(a)
            p.set_delta(a,(q@v).rotation_difference(solved[i]@v)@q)
        return error

    def shape(self,t):
        r,b,d=self.r,self.b,self.data
        def sample(k,default):
            return channels(t,self.profile[k]) if k in self.profile else default
        u=t/self.end
        x,y,z,*angles=sample("body",[.003*math.sin(2*math.pi*u),0,b.leg+b.ankle-.011,0,1,1.3+.4*math.sin(math.tau*u),0,0,0,0])
        if "standing" in d:
            z+=path(t,[(a,h+m*(b.leg+b.ankle-.56)) for a,h,m in d["standing"]])-path(t,[(a,h) for a,h,m in d["standing"]])
        p=b.torso(*angles)
        b.center(p,x,y,z+self.height)
        for s in SIDES:
            leg=sample("leg."+s,[sign(s)*.083,.011,0,0,0,0,sign(s)*.12,1,.03,0])
            if len(leg)==4:
                b.fk(p,s,leg[:2],True,leg[3])
                p.set_delta("foot."+s,rotate(r.left,leg[2]))
            else:
                lx,ly,lz,yaw,roll,pitch,px,py,pz,heel=leg
                q=rotate(r.up,yaw)@rotate(r.front,roll)@rotate(r.left,pitch)
                ly+=float(np.interp(heel,range(81),b.roll[s]))
                if d.get("leg_length_y"):ly+=b.leg
                b.leg_to(p,s,b.point(lx,ly,lz+self.height+b.sole(s,q)),r.vec(px,py,pz),q)
            upper,lower,hand,width,rot,opening,flat=sample("arm."+s,[-8,12,6,14,18,.46,0])
            b.fk(p,s,(upper,lower),spread=width)
            for brace in d.get("braces",[]):
                if s!=brace["side"]:continue
                amount=lead(t,*brace["times"])
                if amount:
                    a,c=self.brace(p,s,brace,amount)
                    hand+=(a-hand)*amount
                    rot+=(c-rot)*amount
                    opening+=(1-opening)*amount
                    flat=amount
            b.palm(p,s,hand,rot,opening,t,fast=bool(self.anchors))
            if flat:b.support_palm(p,s,flat)
        return p

    def calibrate(self):
        """Estimate one rest offset per contact using this skin in the contact pose.
        Only the normal is free and only inside the author's explicit allowance.
        The subsequent half-frame inspection measures the actual result independently.
        """
        import bpy
        from contact import regions
        scene=bpy.context.scene
        active=[(str(j),c) for j,c in enumerate(self.data.get("contacts",[])) if c.get("fit_mm") and c["part"] in self.data.get("tracks",{})]
        if not active:return
        r=self.r
        parts=[(ob,regions(r,ob)) for ob in scene.objects if ob.type=="MESH" and ob.find_armature()==r.obj and not ob.hide_render]
        for ident,c in active:
            if c.get("grasp")=="box-side":
                import box_grip
                box_grip.fit(self,parts,c)
                continue
            if c.get("pad")=="palm":
                import palm_support
                palm_support.fit(self,parts,c,ident)
                continue
            t=(c["from"]+c["to"])*.5
            role=c["part"]
            zone=role.replace("shin.","knee.").replace("foot.","sole.")
            normal=self.direction(c["normal"])
            point=self.world(self.position(c.get("object"),t)+Vector(c["point"]))
            p,_=self.pose(t)
            for name in set(r.names.values())|p.q.keys():
                pb=r.obj.pose.bones[name]
                q=p.q.get(name,IDENTITY)
                if pb.rotation_mode=="QUATERNION":pb.rotation_quaternion=q
                elif pb.rotation_mode=="AXIS_ANGLE":pb.rotation_axis_angle=(q.angle,*q.axis)
                else:pb.rotation_euler=q.to_euler(pb.rotation_mode)
            r.obj.pose.bones[r.names["hips"]].location=p.loc[r.names["hips"]]
            bpy.context.view_layer.update()
            graph=bpy.context.evaluated_depsgraph_get()
            pts=[]
            for ob,pool in parts:
                if zone not in pool:continue
                ev=ob.evaluated_get(graph)
                if len(ev.data.vertices)!=len(ob.data.vertices):continue
                pts.append(transform(ev.matrix_world,coords(ev.data)[pool[zone]]))
            if not pts:continue
            gap=float(((np.concatenate(pts)-np.array(point))@np.array(normal)).min())
            max_delta=c["fit_mm"]*.001/scene.unit_settings.scale_length
            self.fit[ident]=clamp(-gap,-max_delta,max_delta)/self.b.scale

    def apply_track(self,p,t,role,tr,frame):
        b,r=self.b,self.r
        part,s=role.split(".")
        path=tr["path"]
        a,c=path[0][0],path[-1][0]
        left,right=tr.get("fade",[0,0])
        w=weight(t,a-left,a)*(1-weight(t,c,c+right)) if t>c else weight(t,a-left,a)
        if not w:return
        if tr.get("blend_path"):
            origin=self.position(tr.get("space"),t)+Vector(tr.get("offset",[0,0,0]))
            # Extend the interpolant through the first and last target. A
            # clamped endpoint would bring the hand to rest in mid-reach.
            # Use the underlying FK wrist in the track's own moving frame.
            rest=b.pos(p,role)
            local=Vector((rest.dot(r.left),rest.dot(r.front),rest.dot(r.up)))-origin
            if left:path=[[a-left,*local],*path]
            if right:path=[*path,[c+right,*local]]
            pos=Vector(channels(t,path))+origin
        else:
            # Preserve floating-point operation order for existing Actions.
            pos=Vector(channels(t,path))+self.position(tr.get("space"),t)+Vector(tr.get("offset",[0,0,0]))
        raw=pos.copy()
        pressure=0
        flat=self.flat.get(role)
        grasp=self.grasps.get(role)
        close=0.
        free_curl=0.
        released=0.
        recovery_room=None
        opening=None
        gradual=None
        for j,cue in enumerate(self.data.get("contacts",[])):
            if cue["part"]!=role:continue
            begin,finish=cue["from"],cue["to"]
            u=lead(t,begin-.26,begin,finish,finish+.26)
            if grasp:
                close=u
                if b.bundled:
                    # Straighten before contact. Only close the free fingers
                    # again when the wrist has cleared the rim on departure.
                    if t>finish:
                        depth=self.data["objects"][cue["object"]]["size"][1]
                        released=release_weight(t,finish,path,cue["normal"],depth)
                        free_curl=released
                        if tr.get("relax_fingers"):
                            recovery_room=release_clearance(t,finish,path,cue["normal"],depth)
                            if tr["relax_fingers"] in ("unfurl","gradual","soft"):
                                opening=t-finish
                                if tr["relax_fingers"] in ("gradual","soft"):
                                    gradual=SMALL_HAND if b.small else WIDE_HAND
                    else:
                        free_curl=1.-weight(t,begin-.59,begin-.19)
                pos+=Vector(grasp["offset"])*lead(t,begin-.36,begin,finish,finish+.36)
            elif cue.get("fit_mm"):pressure=max(pressure,u)
            pos+=unit(Vector(cue["normal"]))*self.fit.get(str(j),0.)*u
        point=b.point(*pos)
        goal=point if tr.get("blend_path") else p.point(role).lerp(point,w)
        if a<=t<=c:
            frame["trajectory"][role]=dict(world=list(self.world(pos)),requested=list(self.world(raw)),mm=tr.get("tolerance_mm",10))
        if part=="hand":
            from rig import DIGITS
            prior_arm={r.names[k]:p.q.get(r.names[k],IDENTITY).copy()
                       for k in ("upper_arm."+s,"forearm."+s,role)}
            digits={r.names[k]:p.q.get(r.names[k],IDENTITY).copy() for k in (f"{d}{i}.{s}" for d in DIGITS for i in range(1,4)) if k in r.names}
            elbow="forearm."+s
            shoulder="upper_arm."+s
            bend=p.point(elbow)-(p.point(shoulder)+p.point(role))*.5
            guide=tr.get("pole",[sign(s)*.52,-.52,-1])
            if b.bundled and b.small:
                guide=tr.get("alternate_pole",guide)
            pole=r.vec(*guide)
            if released:
                # Let the elbow settle only as the wrist clears the rim.
                pole=pole.lerp(r.vec(sign(s)*.295,-.785,-1),released)
            # Keep the existing elbow plane during the ease-in, including the straight-arm case.
            # Transport the lower arm with the upper one before bending at the elbow.
            # Independent shortest arcs from a hanging wrist can flip above the head.
            initial=p.delta(shoulder),p.delta(elbow)
            origin=p.point(shoulder)
            limit=(r.point(shoulder)-r.point(elbow)).length+(r.point(elbow)-r.point(role)).length
            margin=limit*.034
            travel=(goal-origin).length
            if travel>limit-margin:
                # Smooth the singularity near full extension. Always report residual error.
                reach=limit-margin*math.exp(-(travel-limit+margin)/margin)
                goal=origin+unit(goal-origin)*reach
            # Move the elbow around the shoulder-to-wrist line. Leave the
            # target and palm alone, including the calibrated box grip.
            if "elbow_swivel" in tr:
                angle=channels(t,tr["elbow_swivel"])[0]
                if angle:
                    if travel<1e-8:raise ValueError("肩と手首が重なり、肘の回転軸を決められません")
                    pole=rotate(goal-origin,angle)@pole
            solve_limb(p,(shoulder,elbow,role),goal,unit(bend).lerp(pole,w),r.front)
            dirs=p.point(elbow)-p.point(shoulder),p.point(role)-p.point(elbow)
            for link,child,q,direction in zip((shoulder,elbow),(elbow,role),initial,dirs):
                axis=q@(r.point(child)-r.point(link))
                swing=alignment(axis,r.left,direction,r.left)
                p.set_delta(link,swing@q)
            before=p.delta(role)
            along,normal,_=r.palm_axes(s)
            axis=unit(p.point(role)-p.point(elbow))
            aim=unit(r.vec(*tr["aim"])) if "aim" in tr else axis
            if grasp:
                aim=unit(r.vec(-sign(s)*grasp["yaw"],1,grasp.get("rise",.025)))
                if opening is not None:
                    pitch=(gradual.dip if gradual else 15)*recovery_room*weight(opening,.07,0.58)
                    aim=rotate(r.left,pitch)@aim
            elif "bearing" in tr:
                aim=unit(r.vec(*tr["bearing"]))
            elif "palm" in tr and "aim" not in tr:
                n=unit(r.vec(*tr["palm"]))
                tangent=axis-n*axis.dot(n)
                if tangent.length>.05:aim=unit(tangent)
            palm=r.vec(*tr.get("palm",[-sign(s),0,-.24]))
            if grasp:palm+=r.up*grasp.get("roll",0.)
            if aim.cross(palm).length<1e-4:raise ValueError("手のひらと指先に平行な方向は使えません")
            hold=before.slerp(alignment(along,normal,aim,palm),w)
            p.set_delta(role,hold)
            b.share(p,s,hold,True)
            if flat and w<1.:
                # Preserve neutral wrist alignment as the arm travels to the brace.
                p.set_delta(role,hold.slerp(p.delta(elbow),1.75*w*(1.-w)))
            if "grip" in tr or grasp:
                curls=None
                if grasp:
                    curls={}
                    for k,v in grasp["curls"].items():
                        # Lead with index and thumb, let the outside fingers
                        # follow. Keep both fully fitted endpoint poses intact.
                        bias={"index":.35,"middle":.14,"ring":-.12,"pinky":-.31,"thumb":.22}.get(k,0)
                        mix=close+bias*close*(1-close)
                        if gradual and k=="thumb":
                            mix=1.-weight(opening,.015,gradual.thumb)
                        elif opening is not None and k=="thumb" and not b.small:
                            mix=1.-weight(opening,.015,.36)
                        curls[k]=(.095 if k=="thumb" else 0.)*(1-mix)+v*mix
                        if gradual and k!="thumb":
                            curls[k]=gradual_curl(k,v,opening,recovery_room,gradual,b.small)
                            if tr["relax_fingers"]=="soft":
                                # Keep the first release, then fold the two outer fingers
                                # as the arm comes down. The FK hand takes over at w=0.
                                lag,amount={"index":(.07,0.),"middle":(.05,.035),
                                            "ring":(.028,.135),"pinky":(0.,.182)}[k]
                                # The smaller hand has shorter webbing. Limit compression
                                # between the ring and little fingers on that mesh.
                                gain=.48 if b.small else 1.
                                curls[k]+=gain*amount*recovery_room*lead(opening,.31+lag,.71+lag,.78+lag,1.1+lag)
                        elif opening is not None and k!="thumb":
                            curls[k]=unfurl_curl(k,v,opening,recovery_room,b.small)
                        elif recovery_room is not None and k!="thumb":
                            curls[k]=relax_curl(k,v,mix,t-finish,recovery_room,b.small)
                        elif free_curl and k!="thumb":
                            relaxed={"index":.10,"middle":.16,"ring":.22,"pinky":.30}
                            if released:
                                # Recover the little finger first, then the index.
                                delay={"pinky":.00,"ring":.08,"middle":.18,"index":.26}[k]
                                recovery=weight(released,delay,1.)
                                curls[k]+=(1.-mix)*recovery*(0.69 if b.small else .58)*relaxed[k]
                            else:
                                curls[k]+=(1.-mix)*free_curl*(1. if b.small else .62)*relaxed[k]
                elif flat and b.bundled:
                    grip=tr.get("grip",.18)
                    # Relax while travelling, then unroll the fingers onto the
                    # prop. Move only if the authored wrist path actually lifts.
                    room=1.
                    for cue in self.data.get("contacts",[]):
                        if cue["part"]!=role or not cue.get("fit_mm"):continue
                        if not cue.get("object"):
                            room=0.
                            break
                        ref=Vector(channels((cue["from"]+cue["to"])*.5,path))
                        sep=unit(Vector(cue["normal"])).dot(Vector(channels(t,path))-ref)
                        room=min(room,weight(sep,.003,.026))
                    free=room*(1-pressure)
                    curls={}
                    for k,gain,lag in (("index",.58,.075),("middle",.94,.10),
                                       ("ring",1.15,.135),("pinky",1.30,.165)):
                        curls[k]=grip*gain+lag*free
                fingers(p,s,"fist",clamp((tr.get("grip",.18)-.18)/.76,-.24,1),t,curls=curls)
                for name,prior in digits.items():p.q[name]=prior.slerp(p.q.get(name,prior),w)
                p.cache.clear()
                if grasp and b.bundled and close<1.:
                    # The two white meshes have different webbing. Keep the
                    # fitted contact patches fixed for the full locked hold.
                    unwind=.69 if recovery_room is not None else .45
                    for digit,amount in (("index",4.),("middle",1.),("ring",-2.),("pinky",-7.)):
                        key=digit+"1."+s
                        fan=gradual.fan*weight(opening,0.,gradual.fan_duration) if gradual else 1.-close
                        spread=amount*w*fan*(1. if b.small else .44)*(1.-unwind*released)
                        p.set_delta(key,rotate(hold@normal,sign(s)*spread)@p.delta(key))
            if grasp and grasp.get("spread"):
                thumb="thumb1."+s
                fold=1.-weight(opening,*gradual.opposition) if gradual else close
                p.set_delta(thumb,rotate(hold@along,-sign(s)*grasp["spread"]*w*(.62+.38*fold))@p.delta(thumb))
                if gradual and not b.small:
                    free_thumb(p,s,thumb,opening,w)
            if flat:
                import palm_support
                palm_support.shape(p,s,flat,w)
            elif pressure:b.support_palm(p,s,.15*pressure*w)
            # The index phalanges may not point along the metacarpal at bind time.
            if "aim" in tr and not flat and all("index"+str(i)+"."+s in r.names for i in (2,3)):
                index="index1."+s
                ray=p.point("index3."+s)-p.point("index2."+s)
                delta=ray.rotation_difference(aim)
                p.set_delta(index,IDENTITY.slerp(delta,w*min(1,math.radians(20)/max(delta.angle,1e-6)))@p.delta(index))
            # The IK elbow plane and the authored FK rest can differ even at
            # zero reach. A through-path already eases the wrist position.
            # Let the arm join it earlier to avoid a second acceleration at
            # the start. Keep the original angular envelope for older takes.
            blend=tr.get("blend_path")
            band=.21 if blend else .10
            if w<band:
                u=1.-(1.-(max(0.,w)/band)**.35)**4 if blend else 1.-(1.-w/.10)**8
                for bone,start in prior_arm.items():
                    p.q[bone]=start.slerp(p.q.get(bone,IDENTITY),u)
                p.cache.clear()
            if a<=t<=c and "palm" in tr:
                frame["targets"][s]={"palm":list(self.direction(tr["palm"]))}
            if a<=t<=c and "bearing" in tr:
                frame["targets"].setdefault(s,{})["bearing"]=list(self.direction(tr["bearing"]))
            if a<=t<=c and "aim" in tr:
                frame["targets"].setdefault(s,{})["finger"]=list(self.direction(tr["aim"]))
        elif part=="foot":
            q=p.delta(role)
            b.leg_to(p,s,goal,r.vec(*tr.get("pole",[sign(s)*.23,1,.2])),q)
        else:
            thigh="thigh."+s
            start=p.point(thigh)
            foot="foot."+s
            to_foot=p.point(foot)-p.point(role)
            q=p.delta(foot)
            p.set_delta(thigh,(p.point(role)-start).rotation_difference(goal-start)@p.delta(thigh))
            axis=p.point(foot)-p.point(role)
            p.set_delta(role,axis.rotation_difference(to_foot)@p.delta(role))
            p.set_delta(foot,q)

    def pose(self,t):
        d,b,r=self.data,self.b,self.r
        p=self.shape(t)
        contacts=[s for s in SIDES if any(a<=t<=c for a,c in d.get("plants",dict.fromkeys(SIDES,[[0,self.end]]) if not self.profile else {}).get(s,[]))]
        hands=[brace["side"] for brace in d.get("braces",[]) if brace["times"][1]<=t<=brace["times"][2]]
        if self.anchors:
            for interval in self.anchors:
                if interval[0]<=t<=interval[1]:
                    offset=self.anchor(p,interval)
                    if interval[2]=="feet":contacts=list(SIDES)
                    else:hands=list(SIDES)
                    break
            else:
                a=max(k for k in self.bounds if k<t)
                c=min(k for k in self.bounds if t<k)
                target=self.bounds[a].lerp(self.bounds[c],(t-a)/(c-a))
                offset=target+r.up*(4.905*(t-a)*(c-t)/b.scale)-self.com(p)
            p.offset_hips(p.point("hips")-r.point("hips")+offset*b.h)
        frame=dict(event=0,motion=d["name"],contacts=contacts,targets={},phase=t/self.end,
                   hand_support={s:self.height*b.scale for s in hands},dynamic=bool(self.anchors or self.profile),
                   style=d.get("style",1),trajectory={},planes={})
        if d.get("phases"):
            frame["stage"]=next((label for second,label in reversed(d["phases"]) if second<=t),"")
        for role,tr in sorted(d.get("tracks",{}).items(),reverse=True):self.apply_track(p,t,role,tr,frame)
        for j,c in enumerate(d.get("contacts",[])):
            if c["from"]<=t<=c["to"]:
                k=c.get("object")
                pos=self.position(k,t)
                frame["planes"][str(j)]=dict(role=c["part"],normal=list(self.direction(c["normal"])),
                    world=list(self.world(pos+Vector(c["point"]))),mm=c.get("tolerance_mm",6),lock=c.get("lock",True),
                    object=self.objects[k].name if k else None,center=list(self.world(pos)))
                if c.get("pad"):frame["planes"][str(j)]["pad"]=c["pad"]
                if c.get("grasp"):frame["planes"][str(j)]["grasp"]=c["grasp"]
        return p,frame


def generate_study(r,req):
    doc=read(BUILTIN/(req["motion"]+".json"))
    if "speed" in req:doc["tempo"]=req["speed"]
    return generate_recipe(r,doc,req)


def generate_recipe(r,data,req=None):
    import bpy,copy
    from animation import make_action,write_rotation,ensure_writable,curves
    from rig import DIGITS
    ensure_writable(r)
    validate(data)
    r.require([k+"."+s for s in SIDES for k in ("index1","pinky1","middle1")])
    sc=bpy.context.scene
    token=signature(data)
    d=copy.deepcopy(data)
    solver=Timeline(r,d)
    stage(solver.b,d)
    old=r.obj.animation_data.action if r.obj.animation_data else None
    slot=r.obj.animation_data.action_slot if old else None
    a=make_action(r,"Motion · "+data["name"])
    if old:a["hm_original_action"]=old.name
    if slot:a["hm_original_slot"]=slot.identifier
    fps=sc.render.fps/sc.render.fps_base
    tempo=d.get("tempo",1)
    n=max(2,round(solver.end*fps/tempo))
    if n>24001:raise ValueError("生成時間が長すぎます")
    meta=dict(version=3,sequence=[req or {"motion":d["name"]}],frames={},unknown=sorted(solver.b.warnings),
              recipe=token,rolling_support=bool(solver.anchors or d.get("plants")))
    solver.calibrate()
    meta["scene_props"]=[obj.name for obj in solver.objects.values()]
    meta["contact_plan"]=[dict(role=c["part"],object=solver.objects[c["object"]].name if c.get("object") else None,
         first=1+math.ceil(c["from"]*fps/tempo-1e-6),last=1+math.floor(c["to"]*fps/tempo+1e-6),
         pad=c.get("pad"),grasp=c.get("grasp"),lock=c.get("lock",True),
         mm=c.get("tolerance_mm",6),normal=list(solver.direction(c["normal"]))) for c in d.get("contacts",[])]
    if d.get("rests"):
        import box_rest
        box_rest.save(d["rests"],solver.objects,meta,a,fps/tempo,n)
    if solver.grasps:
        meta["box_grips"]=solver.grasps
        meta["grasp_props"]=[obj.name for obj in solver.objects.values()]
    meta["contact_offsets_mm"]={key:round(v*solver.b.scale*sc.unit_settings.scale_length*1000,4) for key,v in solver.fit.items()}
    previous={}
    hip=r.obj.pose.bones[r.names["hips"]]
    div=max(1,math.ceil(d.get("rate",60)/fps))
    for i in range((n-1)*div+1):
        frame=1+i/div
        t=min(solver.end,i/div/fps*tempo)
        p,meta_frame=solver.pose(t)
        for k,ob in solver.object_keys.items():
            ob.location=solver.world(solver.position(k,t))
            ob.keyframe_insert(data_path="location",frame=frame)
        if i%div==0:meta["frames"][str(int(frame))]=meta_frame
        for name in set(r.names.values())|p.q.keys():
            write_rotation(r.obj.pose.bones[name],p.q.get(name,IDENTITY),frame,previous)
        hip.location=p.loc[hip.name]
        hip.keyframe_insert(data_path="location",frame=frame,group=hip.name)
    periodic_curves(curves(a),periodic=False)
    for ob in solver.object_keys.values():periodic_curves(curves(ob.animation_data.action),periodic=False)
    for role in d.get("tracks",{}):
        if not any(role in f["trajectory"] for f in meta["frames"].values()):
            meta["unknown"].append("軌道に計測できるコマがありません "+role)
    for j,c in enumerate(d.get("contacts",[])):
        if not any(str(j) in f["planes"] for f in meta["frames"].values()):
            meta["unknown"].append("接触が1コマ未満 "+c["part"])
    # Keep the required contacts independently of interpolated target samples.
    # Losing either copy must be observable when re-opening an edited action.
    if meta["contact_plan"]:
        a["hm_contact_spec"]=json.dumps({"contact_plan":meta["contact_plan"],"scene_props":meta["scene_props"]},ensure_ascii=False)
    a["hm_metadata"]=json.dumps(meta,ensure_ascii=False,separators=(",",":"))
    sc.frame_start,sc.frame_end=1,n
    sc.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active=r.obj
    return a
from intent import STUDIES
from recipes import BUILTIN,signature,validate,read

DURATION={name:read(BUILTIN/(name+".json"))["seconds"] for name in STUDIES}
MATTRESS=read(BUILTIN/"bed_up.json")["height"]

def path(t,keys):
    """Shape-preserving cubic. Preserve the velocity through intermediate knots."""
    def slope(i):
        if i==0 or i+1==len(keys):return 0.
        a,b,c=keys[i-1:i+2]
        u=(b[1]-a[1])/(b[0]-a[0])
        v=(c[1]-b[1])/(c[0]-b[0])
        return 2*u*v/(u+v) if u*v>0 else 0.
    if t<=keys[0][0]:return keys[0][1]
    for i,(x,y) in enumerate(keys[1:]):
        if t<=x:
            x0,y0=keys[i]
            u=(t-x0)/(x-x0)
            return y0+(y-y0)*u*u*(3-2*u)+(x-x0)*u*(1-u)*((1-u)*slope(i)-u*slope(i+1))
    return keys[-1][1]


def channels(t,rows):
    from bisect import bisect_right
    i=bisect_right(rows,t,key=lambda row:row[0])
    rows=rows[max(0,i-2):i+2]
    return [path(t,[(row[0],row[j]) for row in rows]) for j in range(1,len(rows[0]))]


def sign(s):return 1 if s=="L" else -1


class Body:
    def __init__(self,r):
        import bpy
        self.r=r
        self.h=r.height
        self.small=r.obj.get('hm_actor')=='female'
        self.bundled=bool(r.obj.get("hm_bundled_actor") and r.obj.get("white_figure"))
        self.origin=r.obj.matrix_world.inverted() @ Vector((0,0,0))
        self.scale=(r.obj.matrix_world.to_3x3()@(r.up*r.height)).length
        if not self.bundled:
            mid=(r.point("thigh.R")+r.point("thigh.L"))*.5
            self.origin+=r.left*mid.dot(r.left)+r.front*mid.dot(r.front)-r.left*self.origin.dot(r.left)-r.front*self.origin.dot(r.front)
        self.warnings=set()
        self.base=upright(r,{"motion":"stand","side":"R"},0,0,0)[0]
        self.shoe={}
        self.roll={}
        from contact import regions
        for s in SIDES:
            clouds=[]
            for obj in bpy.context.scene.objects:
                if obj.type!="MESH" or obj.hide_render or obj.find_armature()!=r.obj:continue
                if self.bundled and obj.name!="12 · Foot."+s:continue
                pts=coords(obj.data)
                if not self.bundled:
                    ids=regions(r,obj).get("sole."+s)
                    if ids is None:continue
                    pts=pts[ids]
                m=r.obj.matrix_world.inverted() @ obj.matrix_world
                clouds.append((transform(m,pts)-np.array(r.point("foot."+s)))/r.height)
            if not clouds:
                self.warnings.add("足裏メッシュを同定できません "+s)
                clouds=[np.array([r.vec(0,0,-.05),r.vec(0,.12,-.05)])]
            self.shoe[s]=np.concatenate(clouds)
            height=np.array([self.sole(s,rotate(r.left,x)) for x in range(81)])
            self.roll[s]=np.r_[0,np.cumsum((height[1:]+height[:-1])*math.pi/360)]
        self.spacing=sum(abs(r.point("thigh."+s).dot(r.left)) for s in SIDES)/self.h/2
        self.ankle=sum(self.sole(s,IDENTITY) for s in SIDES)*.5
        self.leg=sum((r.point(a+".R")-r.point(b+".R")).length for a,b in (("thigh","shin"),("shin","foot")))/r.height

    def point(self,x,y,z):
        return self.origin+self.r.vec(x,y,z)*self.h

    def pos(self,p,bone):return (p.point(bone)-self.origin)/self.h

    def sole(self,s,q):
        return float(-(self.shoe[s]@np.array(q.inverted()@self.r.up)).min())+.00022

    def center(self,p,x,y,z):
        r=self.r
        pivot=(p.point("thigh.R")+p.point("thigh.L"))*.5
        p.offset_hips(p.point("hips")-r.point("hips")+self.point(x,y,z)-pivot)

    def torso(self,pelvis,lumbar,chest,head,yaw=0,lean=0,lift=0):
        r=self.r
        p=Pose(r)
        for role,angle,gain in (("hips",pelvis,.15),("spine",lumbar,.46),("chest",chest,.77),
                                ("neck",.48*chest+.52*head,.92),("head",head,1.)):
            if role not in r.names:continue
            q=rotate(r.left,angle)@rotate(r.up,yaw*gain)@rotate(r.front,lean*gain)
            p.set_delta(role,q@self.base.delta(role))
            if role in ("hips","chest"):
                # Keep the bind correction continuous as yaw or lean passes
                # through zero. Align to the directed axis, not the scene axis.
                pair="thigh." if role=="hips" else "upper_arm."
                line=p.point(pair+"L")-p.point(pair+"R")
                p.set_delta(role,line.rotation_difference(q@r.left)@p.delta(role))
        for s in SIDES:
            key="clavicle."+s
            if key not in r.names:continue
            p.set_delta(key,rotate(p.delta("chest")@r.front,sign(s)*lift)@p.delta(key))
        return p

    def fk(self,p,s,angles,leg=False,spread=0):
        """A continuous sagittal frame even when wrist, elbow and shoulder align."""
        r=self.r
        roles=("thigh","shin","foot") if leg else ("upper_arm","forearm","hand")
        a,b,c=(k+"."+s for k in roles)
        start=r.point(b)-r.point(a)
        base=alignment(start,r.front,-r.up,r.front)
        qa=rotate(r.left,-angles[0])@rotate(r.front,sign(s)*spread)@base
        p.set_delta(a,qa)
        low=rotate(r.left,-angles[1])@(-r.up)
        if not leg:
            low=unit(low+r.left*(sign(s)*.006*spread))
        p.set_delta(b,(qa@(r.point(c)-r.point(b))).rotation_difference(low)@qa)

    def palm(self,p,s,angle,side,openness=0.,t=0,fast=False,yaw=0.,shoulder_roll=0.,curls=None):
        r=self.r
        forward,normal,_=r.palm_axes(s)
        pitch=rotate(r.left,-angle)
        bend=math.radians(side)
        n=-r.left*(sign(s)*math.cos(bend))-r.front*math.sin(bend)
        hand="hand."+s
        fore="forearm."+s
        upper="upper_arm."+s
        if yaw:pitch=rotate(r.up,yaw)@pitch
        hold=alignment(forward,normal,pitch@(-r.up),pitch@n)
        p.set_delta(hand,hold)
        # Keep the elbow and wrist centres. Carry pronation on the long
        # bones instead of twisting the hand by a quarter turn at the wrist.
        self.share(p,s,hold,fast,shoulder_roll)
        fingers(p,s,"open",openness,t,curls=curls)

    def share(self,p,s,hold,fast,shoulder_roll=0.):
        r=self.r
        hand,fore,upper=(k+"."+s for k in ("hand","forearm","upper_arm"))
        from audit import hand_angles
        twist=hand_angles(r,p,s)[2]
        distal=p.delta(fore)
        carry=twist-clamp(twist,-65.,65.)
        if fast:
            # Blend into shoulder rotation without an abrupt rate change at take-off.
            u=clamp((abs(twist)-50.)/30.,0.,1.)
            carry=math.copysign(15*u*u+max(abs(twist)-80,0.),twist)
        p.set_delta(upper,p.delta(upper)@rotate(unit(r.point(fore)-r.point(upper)),carry+shoulder_roll))
        p.set_delta(fore,distal@rotate(unit(r.point(hand)-r.point(fore)),twist))
        p.set_delta(hand,hold)

    def support_palm(self,p,s,amount):
        r=self.r
        # Rotate around the hand's current transverse axis before weight bearing.
        # The thumb is oblique in the two bind poses.
        thumb="thumb1."+s
        if thumb not in r.names:return
        axis=p.delta("hand."+s)@r.palm_axes(s)[0].cross(r.palm_axes(s)[1])
        p.set_delta(thumb,rotate(axis,-(31 if self.small else 43)*amount)@p.delta(thumb))

    def leg_to(self,p,s,goal,pole,rot):
        r=self.r
        solve_limb(p,tuple(k+"."+s for k in ("thigh","shin","foot")),goal,pole,-r.front)
        p.set_delta("foot."+s,rot)


def furnish(b,MATTRESS):
    """Rounded bed with a separate top surface. Local to the new study scene."""
    import bpy
    scale=b.scale
    def box(name,x,y,z,w,l,h,bevel,color):
        world=b.r.obj.matrix_world@b.point(x,y,z)
        bpy.ops.mesh.primitive_cube_add(size=1,location=world)
        ob=bpy.context.object
        ob.name=name
        ob.dimensions=Vector((w,l,h))*scale
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        mod=ob.modifiers.new("Soft edges","BEVEL")
        mod.width=scale*bevel
        mod.segments=7
        mat=bpy.data.materials.new(name)
        mat.diffuse_color=(*color,1)
        mat.use_nodes=True
        shader=mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value=(*color,1)
        shader.inputs["Roughness"].default_value=.72
        ob.data.materials.append(mat)
        return ob
    dark=(.031,.081,.106)
    blue=(.061,.20,.244)
    sea=(.188,.387,.425)
    for x in (-.233,.233):
        for y in (-.485,.485):
            box("Leg",x,y,.056,.055,.055,.112,.009,dark)
    box("Upholstered base",0,0,.135,.637,1.269,.106,.024,blue)
    box("Headboard",0,-.643,.33,.658,.071,.497,.032,blue)
    top=box("Mattress",0,0,MATTRESS-.044,.631,1.235,.088,.028,sea)
    top["hm_study_top"]=MATTRESS*scale
    box("Seam",0,0,MATTRESS-.049,.634,1.238,.005,.002,(.26,.55,.56))
    pad=.020 if b.small else .055
    box("Pillow",0,-.439,MATTRESS+pad/2,.33,.209,pad,.016,(.42,.58,.58))
    box("Folded throw",0,.591,MATTRESS+.011,.628,.056,.024,.011,dark)
    for y in (.578,.585):
        box("Stitch",0,y,MATTRESS+.023,.599,.003,.001,.0004,(.59,.371,.18))


def stage(b,data):
    r=b.r
    import bpy
    sc=bpy.context.scene
    if data.get("stage")=="bed":furnish(b,data["height"])
    if not b.bundled or not sc.camera:return
    camera=sc.camera
    camera.animation_data_clear()
    camera.data.animation_data_clear()
    camera.data.shift_y=camera.data.shift_x=0.
    front,left,up=[(r.obj.matrix_world.to_3x3()@d).normalized() for d in (r.front,r.left,r.up)]
    y,z,span,side,high=data.get("camera",[.12,.51,1.52,.5,.18])
    direction=front*math.sqrt(1-side*side)-left*side+up*high
    camera.location=r.obj.matrix_world@b.point(0,y,z)+direction.normalized()*b.scale*5
    camera.rotation_euler=(-direction).to_track_quat("-Z","Y").to_euler()
    camera.data.ortho_scale=span*b.scale
    sc.render.resolution_x,sc.render.resolution_y=1184,960
    if span>2:sc.render.resolution_y=704
    sc.render.resolution_percentage=100
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                sp=area.spaces.active
                sp.region_3d.view_perspective="CAMERA"
                sp.overlay.show_overlays=False
    return b


