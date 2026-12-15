"""Explicit, non-destructive gait and standing actions on a measured external biped."""
import json
import math
import bpy
import numpy as np
from animation import make_action, write_rotation
from body_profile import measure, geometry, CORE
from rig import Pose, SIDES, alignment, clamp, rotate, solve_limb, unit

import standing_gesture as gestures

PI = math.pi


def ease(x):
    t=clamp(x,0.,1.)
    return t*t*t*(10+t*(6*t-15))


def check_controls(r, roles):
    """Write only direct FK inputs. Never disable constraints or driver evaluation."""
    r.require(CORE)
    ob=r.obj
    ad=ob.animation_data
    if ob.constraints or (ad and any(not t.mute and t.strips for t in ad.nla_tracks)):
        raise ValueError("オブジェクト制御またはNLAの合成を確認してください")
    keys={r.names[k] for k in roles}
    paths={ob.pose.bones[name].path_from_id() for name in keys}
    if ad and any(any(d.data_path.startswith(x+".") for x in paths) or
                  not d.data_path.startswith('pose.bones[') for d in ad.drivers if not d.mute):
        raise ValueError("書き込み先の関節がドライバーで制御されています")
    for p in ob.pose.bones:
        for c in p.constraints:
            if c.mute or c.influence<=0:continue
            if c.type in ("IK","SPLINE_IK") or (p.name in keys and c.type!="LIMIT_ROTATION"):
                raise ValueError("IKまたは駆動される関節を検出。制御を確認してください "+p.name)
        if p.name in keys and (any(p.lock_rotation) or p.lock_rotations_4d and p.lock_rotation_w):
            raise ValueError("回転ロックを確認してください "+p.name)


def translation_bone(r):
    # A connected bone ignores location channels. Ascend only the connected
    # chain and use its first movable parent, in that parent's local axes.
    bone=r.obj.pose.bones[r.names["hips"]]
    while bone.bone.use_connect and bone.parent:
        bone=bone.parent
    ad=r.obj.animation_data
    if (any(bone.lock_location) or any(not c.mute and c.influence for c in bone.constraints)
            or not bone.bone.use_local_location or
            ad and any(not d.mute and d.data_path==bone.path_from_id("location") for d in ad.drivers)):
        raise ValueError("移動できるルートを確認してください "+bone.name)
    return bone


def action_for(r,name):
    ad=r.obj.animation_data
    prior=ad.action if ad else None
    slot=ad.action_slot.identifier if ad and ad.action_slot else None
    action=make_action(r,name)
    if prior:
        action["hm_original_action"]=prior.name
        if slot:action["hm_original_slot"]=slot
    return action


class Stride:
    """Step lengths follow leg reach. Plant phases live in the character's rest frame."""
    def __init__(self,r,profile,steps,floor_z):
        self.r=r
        self.steps=steps
        self.sway_factor=profile["policy"]["sway_factor"]
        self.profile=profile
        self.max_balance_shift=0.
        self.goal=None
        self.limits={}
        self.markers={}
        # Keep the source pose on links we do not key. A posed collar or a
        # middle spine link changes the reachable wrist position even in FK.
        ancestors={b.name for k in ("hand.L","hand.R","head","foot.L","foot.R")
                   for b in r.obj.pose.bones[r.names[k]].parent_recursive}
        keyed={r.names[k] for k in r.names if k.split(".")[0] in
               ("hips","spine","chest","neck","thigh","shin","upper_arm","forearm")}
        self.passive={n:r.obj.pose.bones[n].matrix_basis.to_quaternion() for n in ancestors-keyed}
        self.scale=profile["m_per_local_up"]
        m=r.obj.matrix_world
        self.floor=(floor_z-m.translation.z)*bpy.context.scene.unit_settings.scale_length/self.scale
        self.length=min(x["leg_m"] for x in profile["sides"].values())/self.scale
        self.leg={s:profile["sides"][s]["leg_m"]/self.scale for s in SIDES}
        self.step=profile["fit"]["step_m"]/self.scale
        self.lift=profile["fit"]["lift_m"]/self.scale
        self.spread=profile["fit"]["neutral_hand_lateral_m"]/self.scale
        self.parts=geometry(r)
        self.home={}
        self.soles={}
        for s,sign in zip(SIDES,(1,-1)):
            foot=r.point("foot."+s)
            field=self.parts.get("foot."+s)
            if field is None or len(field)<3:
                raise ValueError("足のスキンが不足。靴底の位置を確認してください "+s)
            self.soles[s]=(field-np.array(foot)) @ np.array([r.front,r.up]).T
            hip=r.point("thigh."+s)
            radius=profile["sides"][s]["shoe_width_m"]*.5/self.scale
            width=max(.48*profile["hip_span_m"]/self.scale,radius+.016*self.length)
            self.home[s]=r.left*(r.point("hips").dot(r.left)+sign*width)+r.front*foot.dot(r.front)
            if abs((self.home[s]-hip).dot(r.left))>.22*self.leg[s]:
                raise ValueError("靴の幅と脚の向きが一致しません。ウェイトを確認してください")
        self.pelvis=min((self.floor-float(self.soles[s][:,1].min())+self.leg[s]*(.978 if self.steps else .995)
                        -(r.point("thigh."+s)-r.point("hips")).dot(r.up)) for s in SIDES)
        self.max_unreachable=0.
        self.outward=0.
        self.shoulder_drop=0.
        self.shoulder_yaw=0.
        self.arm_roll=0.
        self.socket=None
        self.cap=None
        self.forearm_out=None
        self.tilt_support=None
        self.settle_tilt=False
        self.squat_back=self.squat_prep=0.
        self.index_gain=1.
        self.elbow_relief=0.
        self.head_clearance=None
        self.wrist_follow=0.
        self.carry_turn=None
        self.follow_swing=False
        self.extension=.996

    def shoe(self,side,t):
        r=self.r
        y=0.
        u=0.
        flying=False
        for j in range(0 if side=="R" else 1,self.steps,2):
            end=self.step*min(j+1,self.steps-1)
            if t>=j+.945:
                y=end
            elif t>j+.055:
                u=(t-j-.055)/.89
                # Clear the floor before translating the shoe and finish before landing.
                y+=(end-y)*ease((u-.056)/.888)
                flying=True
                break
            else:break
        bump=math.sin(PI*u)**2
        # Thicker shoes cap dorsiflexion. Let the toe trail the lifting ankle.
        toe=max(float(self.soles[side][:,0].max()),.1*self.length)
        pitch=min(math.radians(13),.71*self.lift/toe)*bump**1.38*(1+.15*math.sin(2*PI*u))
        # Forward is -Y. Positive rotation about the character's left axis tips the toe down.
        height=self.floor-float(self.soles[side][:,1].min())+self.lift*bump
        return self.home[side]+r.front*y+r.up*height,rotate(r.left,math.degrees(pitch)),not flying

    def pose(self,t,phase,motion,side):
        r=self.r
        p=Pose(r)
        p.q.update(self.passive)
        walk=self.steps>0
        # Extra time at either end for weight transfer.
        env=ease((t+.55)/1.16)*ease((self.steps+.55-t)/1.16) if walk else 0.
        wave=math.sin(PI*t)*env
        turn=math.cos(PI*t)*env
        breath=math.sin(2*PI*phase-.56)
        # Positive about anatomical left rotates the forward axis downward.
        def dip(lead):
            t=phase+lead
            return (ease((t-.12)/.23)-ease((t-.40)/.31)
                    -.075*(ease((t-.60)/.14)-ease((t-.75)/.18))) if motion=="nod" else 0.
        nod=dip(0.)
        if walk:
            forward=.5*(t*t if 0<t<1 else 0 if t<=0 else
                        2*(self.steps-1)-(self.steps-t)**2 if self.steps-1<t<self.steps else
                        2*(self.steps-1) if t>=self.steps else 2*t-1)*self.step
        else:forward=0.
        shoes={s:self.shoe(s,t) for s in SIDES}
        sway=(.077*wave+.003*breath)*self.length*self.sway_factor
        p.set_delta("hips", rotate(r.up,-4.1*turn) @ rotate(r.front,-1.8*wave))
        height=self.pelvis+self.length*(.010*wave**2-.019*turn**2-.010*nod)
        gesture=gestures.Gesture(motion,phase,side) if motion in gestures.ACTIONS else None
        if gesture:
            dx,dy,dz=gesture.translation(self)
            dy-=self.length*self.squat_back*gesture.squat
            sway+=dx
            forward+=dy
            height+=dz
        offset=r.vec(sway,forward,0.)
        for s in SIDES:
            diff=shoes[s][0]-p.point("thigh."+s)-offset
            maxz=math.sqrt(max(0.,(self.extension*self.leg[s])**2-diff.dot(r.front)**2-diff.dot(r.left)**2))
            ceiling=r.point("hips").dot(r.up)+diff.dot(r.up)+maxz
            zone=self.length*(.026 if walk else .005)
            height=min(height,ceiling)-max(0.,zone-abs(height-ceiling))**2/(4.*zone)
        p.offset_hips(offset+r.up*(height-r.point("hips").dot(r.up)))
        contacts=[]
        for s in SIDES:
            target,q,plant=shoes[s]
            roles=tuple(k+"."+s for k in ("thigh","shin","foot"))
            err=solve_limb(p,roles,target,r.front,-r.front)
            self.max_unreachable=max(self.max_unreachable,err*self.scale)
            p.set_delta(roles[2],q)
            if "toe."+s in r.names:p.set_delta("toe."+s,q)
            if plant:contacts.append(s)
        for k,f in (("spine",.44),("chest",1.0)):
            if k in r.names:
                p.set_delta(k,rotate(r.up,(-4.1+7.6*f)*turn) @
                            rotate(r.front,.86*wave*f) @ rotate(r.left,(2.6*env+4*dip(.035)+.65*breath)*f))
        if "neck" in r.names:p.set_delta("neck",rotate(r.up,1.3*turn) @ rotate(r.left,7*nod+.52*env))
        p.set_delta("head",rotate(r.up,.58*turn) @ rotate(r.left,13.5*dip(-.03)+.25*breath+.54*env))
        if gesture:gesture.torso(p)
        if self.head_clearance:
            rise,back,angle=self.head_clearance
            u=gesture.a if gesture else max(0.,dip(-.03))
            name=r.names["head"]
            p.loc[name]=r.rot[name].inverted()@((r.up*rise-r.front*back)*(u*(2.-u)/self.scale))
            p.cache.clear()
            if angle:p.set_delta("head",rotate(r.left,angle*u)@p.delta("head"))
        if self.tilt_support:
            from shoulder_fit import support_tilt
            tilt_arm,tilt_fore=support_tilt(p,gesture,self.tilt_support,self.scale)
        # The clearance needed under the tilted head need not hold the
        # sleeves out at rest. Ease back to the checked peak before contact.
        rest=(1.-gesture.head)**2 if self.settle_tilt else 0.
        if "chest" in r.names and "head_pitch" in self.limits:
            from body_profile import head_angles
            a=head_angles(r,p)["head_pitch"]
            lo,hi=self.limits["head_pitch"]
            guard=min(.2,(hi-lo)/4)
            delta=clamp(a,lo+guard,hi-guard)-a
            p.set_delta("head",p.delta("chest") @ rotate(r.left,delta) @ p.delta("chest").inverted() @ p.delta("head"))
        for s,sign in zip(SIDES,(1,-1)):
            arm,fore,hand=[k+"."+s for k in ("upper_arm","forearm","hand")]
            if self.socket or self.cap:
                # Unconnected, separate pieces only. Keep the offset constant
                # in the chest frame, with no change to segment lengths.
                lateral,drop=self.socket or (-self.cap[0],-self.cap[1])
                if rest:
                    reach=min(self.profile["sides"][j]["arm_m"] for j in SIDES)
                    lateral-=.008*reach*rest
                    drop-=.020*reach*rest
                key=r.names[arm]
                p.loc[key]=r.rot[key].inverted() @ ((r.left*(sign*lateral)-r.up*drop)/self.scale)
                p.cache.clear()
            if self.shoulder_drop and "clavicle."+s in r.names:
                p.joint("clavicle."+s,r.front,-sign*self.shoulder_drop)
            if gesture:gesture.collar(p,s,sign)
            if self.shoulder_yaw:
                collar="clavicle."+s
                p.set_delta(collar,rotate(r.up,-sign*self.shoulder_yaw) @ p.delta(collar))
            upper=r.point(fore)-r.point(arm)
            lower=r.point(hand)-r.point(fore)
            span=upper.length+lower.length
            lag=-sign*math.cos(PI*(t-.115))*env
            offer=(ease((phase-.08)/.43)-ease((phase-.66)/.31)) if motion=="reach" and s==side else 0.
            swing=math.radians(-8.+15.*lag+47.*offer+.65*breath)
            shoulder=p.point(arm)
            if self.socket or self.cap:
                # Compute the gesture from the same unshifted shoulder.
                shoulder=shoulder-p.parent_delta(arm) @ (r.rot[key] @ p.loc[key])
            outward=clamp((self.spread-abs((shoulder-p.point("hips")).dot(r.left)))/span,.08,.43)+self.outward
            # The elbow has only the upper arm to clear the side of the torso.
            sleeve=self.profile["sides"][s].get("forearm_radius_m")
            hip=self.profile["pelvis_half_width_m"]
            if sleeve and hip:
                width=abs((shoulder-p.point("hips")).dot(r.left))
                ratio=((hip+sleeve)/self.scale-width)/upper.length
                ratio=clamp(ratio,0.,.60)
                outward=max(outward,ratio/math.sqrt(1.-ratio*ratio)-.085+self.outward)
            swing_add,flex,spread=gesture.arm(s) if gesture else (0.,0.,0.)
            if self.squat_back:swing_add+=self.squat_prep*(1.-gesture.squat)
            if self.elbow_relief:
                flex-=self.elbow_relief*gestures.pulse(phase,.047 if s!=side else .022)
            swing+=math.radians(swing_add)
            outward+=spread-.006*rest
            if self.wrist_follow:
                delay=.026 if s==side else .056
                accent=gestures.pulse(phase,delay)
                amplitude=self.wrist_follow*(1. if s==side else .68)
                outward-=.015*amplitude*accent
            out=r.left*sign
            down=-r.up
            shaft=unit(down*math.cos(swing)+r.front*math.sin(swing)+out*(outward+.102))
            # Near a forward reach the fixed front vector becomes nearly
            # parallel to the shaft. Transport the elbow plane with the swing.
            pole=(r.front*math.cos(swing)+r.up*math.sin(swing)) if self.follow_swing else r.front
            p.set_delta(arm,alignment(upper,r.front,shaft,pole))
            elbow=math.radians(15.+6.*(.5+.5*lag)+30.*offer+flex)
            if self.wrist_follow:
                # Do not drive the elbow to its deepest fold on the beat.
                # Spread the gesture in space; the hand settles after the elbow.
                elbow-=math.radians(1.26*amplitude*accent)
            # Clearance needed by the elbow does not have to propagate to
            # the wrist. Retain gesture spread and steer the distal link separately.
            distal=outward if self.forearm_out is None else outward+(self.forearm_out-self.outward)
            distal-=.006*rest
            if self.wrist_follow:distal+=.021*amplitude*accent
            aim=unit(down*math.cos(swing+elbow)+r.front*math.sin(swing+elbow)+out*(distal-.101-.06*offer))
            parent=p.delta(arm)
            q=(parent @ lower).rotation_difference(aim) @ parent
            # Roll about the current shaft after computing the forearm target.
            # Setting the forearm in rig space compensates the new parent roll.
            if self.arm_roll or rest:p.set_delta(arm,rotate(shaft,sign*(self.arm_roll-2.5*rest)) @ parent)
            p.set_delta(fore,q)
            p.set_delta(hand,q)
            if self.carry_turn and self.carry_turn[0]==s:
                # Preserve the declared object's transform relative to the
                # hand. Pitch from the shoulder, roll around the new shaft.
                _,upper_pitch,lower_pitch,twist=self.carry_turn
                p.set_delta(arm,rotate(r.left,upper_pitch) @ p.delta(arm))
                p.set_delta(fore,rotate(r.left,lower_pitch) @ q)
                axis=unit(p.point(hand)-p.point(fore))
                held=rotate(axis,sign*twist) @ p.delta(fore)
                p.set_delta(fore,held)
                p.set_delta(hand,held)
            if self.tilt_support:
                p.set_delta(arm,tilt_arm @ p.delta(arm))
                p.set_delta(fore,tilt_fore @ q)
                p.set_delta(hand,tilt_fore @ q)
            if self.wrist_follow:
                late=gestures.pulse(phase,delay+.064)
                lag_angle=amplitude*(1.45*(accent-late)+.48*late
                                    +.26*late*math.sin(4*PI*(phase-delay)))
                p.set_delta(hand,rotate(r.left,lag_angle) @ q)
            if r.palm_reference(s)=="pinky1":
                from controls import fingers
                fingers(p,s,"relax",.64-.26*offer,phase)
                if gesture:gesture.fingers(p,s,self.index_gain)
        if not walk:
            from audit import measure_com
            com=measure_com(r,p,self.profile,self.markers)
            if com is not None:
                # A light counter-shift towards the shoe centres. Resolve both legs
                # again from their unchanged targets, never translate a planted foot.
                centre=sum((shoes[s][0] for s in SIDES),r.up*0.)*.5
                diff=centre-com
                shift=r.vec(diff.dot(r.left),diff.dot(r.front),0.)
                shift*=.45/(1.+shift.length/(.065*self.length))
                self.max_balance_shift=max(self.max_balance_shift,shift.length*self.scale)
                p.offset_hips(offset+shift+r.up*(height-r.point("hips").dot(r.up)))
                for s in SIDES:
                    roles=tuple(k+"."+s for k in ("thigh","shin","foot"))
                    err=solve_limb(p,roles,shoes[s][0],r.front,-r.front)
                    self.max_unreachable=max(self.max_unreachable,err*self.scale)
                    p.set_delta(roles[2],shoes[s][1])
                    if "toe."+s in r.names:p.set_delta("toe."+s,shoes[s][1])
        if self.goal is not None:
            roles=tuple(k+"."+side for k in ("upper_arm","forearm","hand"))
            a,b,c=roles
            v=self.goal-p.point(a)
            lo,hi=self.profile["sides"][side]["arm_reach_m"]
            d=v.length*self.scale
            if not lo+.0002<d<hi-.0002:
                raise ValueError(f"手首目標が腕の到達範囲外です {side} {d:.3f}m / {lo:.3f}～{hi:.3f}m")
            weight=ease((phase-.08)/.43)-ease((phase-.66)/.31)
            if weight>0:
                # Preserve the existing twist and elbow side as the end effector moves.
                start=p.point(a)
                line=p.point(c).lerp(self.goal,weight)-start
                toward=unit(line)
                length=line.length
                u,w=[x/self.scale for x in self.profile["sides"][side]["arm_segments_m"]]
                if length<=abs(u-w)+1.e-6:raise ValueError("手首の経路が肩に近すぎます")
                along=(length**2+u*u-w*w)/(2*length)
                pole=p.point(b)-start
                bend=unit(pole-toward*pole.dot(toward))
                joint=toward*along+bend*math.sqrt(max(0.,u*u-along*along))
                p.set_delta(a,(p.point(b)-start).rotation_difference(joint) @ p.delta(a))
                p.set_delta(b,(p.point(c)-p.point(b)).rotation_difference(line-joint) @ p.delta(b))
                p.set_delta(c,p.delta(b))
        for name in self.passive:
            if (self.shoulder_drop or self.shoulder_yaw or motion in gestures.COLLARS) and any(name==r.names.get("clavicle."+s) for s in SIDES):continue
            p.q.pop(name,None)
        return p,contacts


def generate_fit(r,seq,options,*,gain=1.,outward=0.,shoulder_drop=0.,extension=.996,variant=0,stance=0.,
                 shoulder_yaw=0.,follow_swing=False,arm_roll=0.,socket=None,cap=None,forearm_out=None,
                 tilt_support=None,wrist_follow=0.,carry_turn=None,settle_tilt=False,
                 squat_support=None,slot_turn=None,head_clearance=None,index_gain=1.,elbow_relief=0.):
    if len(seq)!=1 or seq[0]["motion"] not in gestures.ACTIONS|{"walk","stand","nod","reach","handspring"}:
        raise ValueError("体格別生成には対応する単独動作を指定してください。対応一覧は references/体格別の操作.md を参照")
    item=seq[0]
    gestures.validate(r,item)
    allowed={"motion","side","speed","seconds","intensity","hold","style","emotion"}
    if item["motion"]=="reach":allowed.add("target_world")
    if (set(item)-allowed or
            item.get("emotion","neutral")!="neutral" or item.get("intensity",1)!=1 or item.get("style",1)!=1):
        raise ValueError("体格に合わせる単独動作での目標物や演技指定は未対応")
    import character
    options=character.resolve({},options)
    if set(options)-character.OPTIONS-{"sample_hz","half_frames"}:raise ValueError("体格別の生成は人物設定と水平な固定床を使います")
    profile=measure(r,options.get("body_type","auto"))
    if item.get("hold",.28)!=.28:raise ValueError("体格別生成で待ち時間の指定には未対応です")
    if not profile["ready"]:raise ValueError("体格計測の不足または軸を確認してください "+str(profile["missing_or_conflicting"]))
    check_controls(r,r.names)
    if r.obj.animation_data and r.obj.animation_data.action:
        raise ValueError("新規の体格別生成はアクティブな動作のない人物を使用してください。既存の動きは検査・接地補正できます")
    scene=bpy.context.scene
    fps=scene.render.fps/scene.render.fps_base
    motion=item["motion"]
    if options.get("held_items"):
        from shoulder_fit import hand_attachments
        from held_items import binding
        bound=binding(r,scene.objects,hand_attachments(r,scene.objects),options["held_items"])
        if not bound["active"]:raise ValueError(bound["reason"])
        if motion not in ("breathe","adjust","tilt","laugh","explain","angry","spread","weight"):
            raise ValueError("固定した小物を持つ体格別生成には両手を床に着かない立位の仕草を選んでください")
    if options.get("grip_slots"):
        from held_items import checked_slot
        slot=checked_slot(r,scene.objects,options)
    if slot_turn is not None:
        from mathutils import Vector
        if (not options.get("grip_slots") or not carry_turn or len(slot_turn)!=4 or
                not any(slot_turn[:3]) or any(x not in (-1,0,1) for x in slot_turn[:3])
                or not 0<slot_turn[3]<=25.):
            raise ValueError("専用の小物ボーンと持ち替え範囲を確認してください")
        grip=slot.matrix_basis.to_quaternion() @ rotate(unit(Vector(slot_turn[:3])),slot_turn[3])
    if elbow_relief and (motion!="explain" or not arm_roll or not 0<elbow_relief<=1. or options.get("held_items")):
        raise ValueError("説明の仕草でのみ肘の曲げを小さく調整できます")
    if index_gain!=1. and (motion!="angry" or not .75<=index_gain<1. or options.get("held_items")):
        raise ValueError("自由な手の怒りの仕草でのみ人差し指の握りを調整できます")
    if head_clearance is not None:
        from shoulder_fit import separate_head,hand_attachments
        arm=min(profile["sides"][s]["arm_m"] for s in SIDES)
        if (not socket or motion not in ("squat","nod","spread") or not separate_head(r,scene.objects)
                or hand_attachments(r,scene.objects) or len(head_clearance)!=3
                or not 0<math.hypot(*head_clearance[:2])<=.085*arm or not 0<=head_clearance[0]
                or not abs(head_clearance[2])<=(6. if motion=="squat" else 0.)):
            raise ValueError("頭の独立性、移動量と首のない人物の姿勢を確認してください")
    if squat_support is not None:
        if (motion!="squat" or not socket or len(squat_support)!=2
                or not 0<squat_support[0]<=.13 or not -2.<=squat_support[1]<=0.):
            raise ValueError("しゃがみの腰と腕の補正範囲を確認してください")
    if carry_turn is not None:
        if (not socket or len(carry_turn)!=4 or list(options.get("held_items",{}))!=[carry_turn[0]]
            or not all(abs(v)<=limit for v,limit in zip(carry_turn[1:],(12.,6.,16.)))):
            raise ValueError("保持指定と腕の補正範囲を確認してください")
    if settle_tilt and (not tilt_support or not -17.5<=arm_roll<=20. or
                        forearm_out is None or not -.288<=forearm_out<=.1):
        raise ValueError("首を戻すときの上腕の向きと袖の位置を確認してください")
    if tilt_support is not None:
        from shoulder_fit import separate_head,hand_attachments
        length=min(profile["sides"][s]["arm_m"] for s in SIDES)
        if (not socket or (settle_tilt and (socket[0]<=.008*length or socket[1]<=.020*length))
                or motion!="tilt" or not separate_head(r,scene.objects)
                or hand_attachments(r,scene.objects) or len(tilt_support)!=4
                or not all(0<value<=limit for value,limit in zip(tilt_support,(.2,1.6,1.,.085*length)))):
            raise ValueError("頭と胴の接続・移動範囲を確認してください")
    if wrist_follow and (not socket or motion!="explain" or options.get("held_items") or not 0<wrist_follow<=9.):
        raise ValueError("手首の追従は独立した袖の説明動作でのみ使用できます")
    if forearm_out is not None and (not (socket or cap) or not -.3<=forearm_out<=.1):
        raise ValueError("独立した袖か肩パーツのある人物でのみ手首の横幅を調整できます")
    if arm_roll or socket or cap:
        from shoulder_fit import modular_arms
        if (motion not in gestures.ACTIONS and not (socket and motion in ('stand','nod'))) or not abs(arm_roll)<=20.:
            raise ValueError("自由な腕の仕草でのみ肩の調整を試せます")
        if socket and (not modular_arms(r,profile,scene.objects,options.get("held_items")) or
                       not 0<math.hypot(*socket)<=.21*profile["shoulder_span_m"]):
            raise ValueError("肩と胴の結合または移動範囲を確認してください")
        if cap:
            from shoulder_contour import find_caps
            from shoulder_fit import hand_attachments
            length=min(profile["sides"][s]["arm_m"] for s in SIDES)
            if (socket or not 0<math.hypot(*cap)<=.065*length or cap[0]<=0
                    or hand_attachments(r,scene.objects) or not find_caps(r,scene.objects)
                    or any(r.obj.pose.bones[r.names["upper_arm."+s]].location.length>1.e-7 for s in SIDES)):
                raise ValueError("肩が独立した形状か、移動可能な骨かを確認してください")
    steps=6 if motion=="walk" else 0
    from intent import LIBRARY
    default=LIBRARY.get(motion,{}).get("seconds",2.4)
    duration=(.51*(steps+1.1) if steps else 2.5)
    if "seconds" in item and item["seconds"]!=default:
        duration=item["seconds"]
    duration/=item.get("speed",1.)
    frames=round(duration*fps)
    if not 8<=frames<=3600:raise ValueError("再生速度と尺を確認してください")
    floor=options.get("floor_z",r.obj.matrix_world.translation.z)
    carrier=translation_bone(r)
    if carrier.parent:
        parent_delta=carrier.parent.matrix @ carrier.parent.bone.matrix_local.inverted()
        if (parent_delta.translation.length>1e-5 or parent_delta.to_quaternion().to_exponential_map().length>1e-5
                or max(abs(x-1) for x in parent_delta.to_scale())>1e-5):
            raise ValueError("ルートより上に初期変形があるため座標系を確認してください")
    if motion=="handspring":
        from body_spring import bake
        return bake(r,profile,carrier,seq,options,floor,fps,variant)
    solver=Stride(r,profile,steps,floor)
    solver.markers=character.check_markers(r,options.get("com_landmarks",{}))
    solver.limits=options.get("character_limits",{})
    if "target_world" in item:
        from mathutils import Vector
        solver.goal=r.obj.matrix_world.inverted() @ Vector(item["target_world"])
    extension=min(extension,profile["policy"]["leg_extension"])
    scene.frame_start,scene.frame_end=1,frames+1
    solver.outward,solver.shoulder_drop,solver.extension=outward,shoulder_drop,extension
    solver.shoulder_yaw,solver.follow_swing=shoulder_yaw,follow_swing
    solver.arm_roll,solver.socket=arm_roll,socket
    solver.cap,solver.forearm_out=cap,forearm_out
    solver.tilt_support,solver.wrist_follow=tilt_support,wrist_follow
    solver.settle_tilt=settle_tilt
    solver.head_clearance=head_clearance
    solver.index_gain=index_gain
    solver.elbow_relief=elbow_relief
    if squat_support:solver.squat_back,solver.squat_prep=squat_support
    solver.carry_turn=carry_turn
    if stance:
        # A new stance is chosen before frame one. Never move a planted
        # target over time, or edit the feet of a supplied Action here.
        for side,sign in zip(SIDES,(1.,-1.)):
            solver.home[side]+=r.left*(sign*solver.length*stance)
    solver.lift*=gain
    solver.step*=math.sqrt(gain)
    meta={"version":2,"sequence":seq,"frames":{},"body_fit":{"floor_z":floor,"steps":steps,
          "step_m":solver.step*solver.scale if steps else 0,"lift_m":solver.lift*solver.scale if steps else 0,"gain":gain,"duration":frames/fps}}
    meta["body_fit"].update(arm_lateral_ratio_delta=outward,shoulder_drop_deg=shoulder_drop,
                            max_leg_extension=extension)
    if shoulder_yaw or follow_swing:
        meta["body_fit"].update(shoulder_yaw_deg=shoulder_yaw,follow_swing=follow_swing)
    if arm_roll:meta["body_fit"]["upper_arm_roll_deg"]=arm_roll
    if cap:meta["body_fit"]["cap_offset_m"]=list(cap)
    if forearm_out is not None:meta["body_fit"]["forearm_lateral_ratio_delta"]=forearm_out
    if socket:meta["body_fit"]["separate_shoulders_m"]=list(socket)
    if tilt_support:meta["body_fit"]["tilt_support"]=list(tilt_support)
    if elbow_relief:meta["body_fit"]["elbow_relief_deg"]=elbow_relief
    if index_gain!=1.:meta["body_fit"]["index_gain"]=index_gain
    if head_clearance:meta["body_fit"]["head_clearance"]=list(head_clearance)
    if settle_tilt:meta["body_fit"]["settle_tilt"]=True
    if squat_support:
        meta["body_fit"].update(squat_support=list(squat_support),extra_hip_travel_m=solver.length*solver.scale*solver.squat_back)
    if wrist_follow:meta["body_fit"]["wrist_follow_deg"]=wrist_follow
    if carry_turn:meta["body_fit"]["carry_turn"]=list(carry_turn)
    if slot_turn:meta["body_fit"]["slot_turn"]=list(slot_turn)
    if stance:meta["body_fit"]["stance_added_per_side_m"]=solver.length*stance*solver.scale
    character.store(meta["body_fit"],options,profile)
    action=action_for(r,"Fit · "+motion)
    prev={}
    hip=carrier
    meta["body_fit"]["translation_bone"]=hip.name
    divisions=max(1,math.ceil(96/fps)) if steps else 1
    for i in range(frames*divisions+1):
        phase=i/(frames*divisions)
        pose,contacts=solver.pose(phase*(steps+1.1)-.55,phase,motion,item.get("side","R"))
        frame=1+i/divisions
        if tilt_support or head_clearance:
            bone=r.obj.pose.bones[r.names["head"]]
            bone.location=pose.loc[bone.name]
            bone.keyframe_insert(data_path="location",frame=frame,group=bone.name)
        if slot_turn:pose.q[slot.name]=grip.copy()
        for name,q in pose.q.items():
            write_rotation(r.obj.pose.bones[name],q,frame,prev)
        if socket or cap:
            for s in SIDES:
                bone=r.obj.pose.bones[r.names["upper_arm."+s]]
                bone.location=pose.loc[bone.name]
                bone.keyframe_insert(data_path="location",frame=frame,group=bone.name)
        hip.location=r.rot[hip.name].inverted() @ (r.rot[r.names["hips"]] @ pose.loc[r.names["hips"]])
        hip.keyframe_insert(data_path="location",frame=frame,group=hip.name)
        if i%divisions==0:
            meta["frames"][str(int(frame))]={"contacts":contacts,"motion":motion,"phase":phase,
                                           "dynamic":bool(steps),"event":0}
            if solver.goal is not None and .51<=phase<=.66:
                meta["frames"][str(int(frame))]["trajectory"]={"hand."+item.get("side","R"):
                    {"world":item["target_world"],"mm":3.}}
    meta["body_fit"]["balance_shift_m"]=solver.max_balance_shift
    if solver.max_unreachable>.0002:raise ValueError("脚の到達距離を超えました")
    # Preserve continuous key velocities; the evaluated sole is verified
    # between keys by the same inspection path used for third-party Actions.
    from animation import curves
    for curve in curves(action):
        keys=curve.keyframe_points
        for i,key in enumerate(keys):
            key.interpolation="BEZIER"
            left=keys[max(i-1,0)].co
            right=keys[min(i+1,len(keys)-1)].co
            key.handle_left_type=key.handle_right_type="FREE"
            slope=(right-left)*(1./6)
            key.handle_left=key.co-slope
            key.handle_right=key.co+slope
        curve.update()
    if motion=="gaze":
        from facial import write_face
        meta["unknown"]=[]
        for row in meta["frames"].values():row["event"]=0
        write_face(r,meta)
        if meta["unknown"]:raise ValueError("、".join(meta["unknown"]))
    action["hm_metadata"]=json.dumps(meta,separators=(",",":"))
    scene.frame_set(1)
    return action

def alternatives(r,report):
    """Diagnose by the actual vertices and components. Do not select by filename or head count."""
    if any(i["code"]=="lower_surface" and i["role"].startswith("hand.") for i in report["issues"]):
        yield {"outward":.074}
        yield {"outward":.145}
    yield {"gain":.76}
    knee=any(x["component"]=="knee_flexion" for x in report["issues"])
    shoulder=shoulder_strain(r,report)
    if any(i["code"] in ("fit_surface","limb_surface") for i in report["issues"]):
        yield dict(gain=.75,outward=.145)
    if knee or shoulder:
        yield dict(gain=.58,outward=.12 if shoulder else 0.,extension=.978 if knee else .996)
    if shoulder and all("clavicle."+s in r.names for s in SIDES):
        yield dict(gain=.58,outward=.27,shoulder_drop=12.,extension=.974 if knee else .996)


def shoulder_strain(r,report):
    # Include a shoulder edge hidden behind a larger deformation elsewhere.
    for name,history in report.get("strain_history",{}).items():
        mesh=bpy.context.scene.objects.get(name)
        if not mesh:continue
        bones={r.names.get(k+"."+s) for s in SIDES for k in ("clavicle","upper_arm")}
        if any(mesh.vertex_groups[g.group].name in bones
               for i in {v for row in history["intervals"] for v in row["vertices"]}
               for g in mesh.data.vertices[i].groups if g.weight>.1):
            return True
    for issue in report["issues"]:
        if issue["code"]!="mesh_strain":continue
        mesh=bpy.context.scene.objects.get(issue["role"])
        if not mesh:continue
        groups={mesh.vertex_groups[g.group].name for i in issue.get("vertices",())
                if 0<=i<len(mesh.data.vertices) for g in mesh.data.vertices[i].groups if g.weight>.1}
        if any(r.names.get(link+"."+side) in groups for link in ("clavicle","upper_arm") for side in SIDES):
            return True
    return False


def collar_trials(r,report,knee):
    # Only generated, unanchored gestures. Preserve duration, swing,
    # expression and foot targets. These are search offsets, not ROM data.
    if not all("clavicle."+s in r.names for s in SIDES):return
    if not shoulder_strain(r,report):return
    for s in SIDES:
        bone=r.obj.pose.bones[r.names["clavicle."+s]]
        if any(bone.lock_rotation) or (bone.lock_rotations_4d and bone.lock_rotation_w):return
        if bone not in r.obj.pose.bones[r.names["upper_arm."+s]].parent_recursive:return
    for yaw,out,drop,follow in ((-7.,0.,0.,False),(-10.,0.,0.,True),(-14.,0.,0.,True),
                                (-7.,.06,7.,True),(7.,0.,0.,True),(14.,0.,7.,True),
                                (-14.,.06,0.,True),(-7.,.12,0.,True)):
        yield dict(shoulder_yaw=yaw,outward=out,shoulder_drop=drop,follow_swing=follow,
                   extension=.978 if knee else .996)


def lost_checks(before,after):
    """A gesture may move out of the posterior-extension test region.
    Count the screen itself on each side and compare the other joint checks
    separately. Never count an inapplicable angle as a passing sample.
    """
    import body_shape
    lost=body_shape.lost(before,after)
    for side,prior in before["coverage"].get("posterior_extension",{}).items():
        current=after["coverage"].get("posterior_extension",{}).get(side,{})
        if current.get("screened",0)<prior["screened"]:
            lost.append("肩の後方伸展の判定不足 "+side)
    def count(report,code):
        n=report["metrics"].get(code,{}).get("observations",0)
        if code=="joint_coupling":
            n-=sum(v["applicable"] for v in report["coverage"].get("posterior_extension",{}).values())
        return n
    for code in before["metrics"]:
        if count(after,code)<count(before,code):lost.append(code)
    for name,prior in before.get("strain_history",{}).items():
        current=after.get("strain_history",{}).get(name,{})
        if current.get("measured",0)<prior["measured"]:lost.append("辺の測定不足 "+name)
    if before["frames"]!=after["frames"] or before["coverage"]["sample_count"]!=after["coverage"]["sample_count"]:
        lost.append("検査区間または測定数の違い")
    return lost


def evaluate_fit(r,seq,source,options,style):
    """A smaller step is optional. Keep it only if the same inspection is clear."""
    from animation import action_meta
    from audit import inspect
    from take_state import remember,restore
    from collections import Counter
    ad=r.obj.animation_data
    original=ad.action
    times=[]
    attempts=[]

    trajectory=[] if seq[0]["motion"] in gestures.ACTIONS|{"stand","nod"} else None
    def check(path=None):
        report=inspect(r,constraints=options,style=style,meshes=True,comparison_times=times,arm_path=path)
        report["findings"]=len(report["issues"])
        attempts.append(dict(action=ad.action.name,**action_meta(r)["body_fit"],
                             findings=report["findings"],counts=dict(Counter(i["code"] for i in report["issues"])),
                             missing=report["coverage"]["missing"],samples=report["coverage"]["sample_count"]))
        return report

    import body_shape
    initial=check(trajectory)
    if (trajectory is not None and initial.get("hand_attachments")
            and not initial.get("held_items",{}).get("active")):
        return initial,attempts
    if seq[0]["motion"]=="handspring" and r.obj.get("hm_auto_rig"):
        # Retry with a wider arm path. A second pass may never drop a check,
        # retime the clip or treat an unmeasured interval as a clear take.
        candidates=[(original,initial)]
        def assess(report):
            evidence=report["metrics"]
            compared=("palm_patch","hand_support_height","hand_support_drift","mesh_strain",
                      "fit_surface","fit_floor","sole_patch","character_limit","digit_surface","hand_fold")
            values={k:evidence[k]["max"] for k in compared if k in evidence and evidence[k]["observations"]}
            complete=(len(values)==len(compared) and not report["coverage"]["missing"]
                      and not body_shape.lost(initial,report)
                      and report["coverage"]["sample_count"]==initial["coverage"]["sample_count"]
                      and report["frames"]==initial["frames"]
                      and all(evidence.get(k,{}).get("observations",0)>=v["observations"]
                              for k,v in initial["metrics"].items() if v["observations"]))
            attempts[-1].update(peaks=values,comparable=complete,selected=False)
            return complete and not report["issues"]
        approved=assess(initial)
        if not approved and attempts[0]["comparable"]:
            # A larger stance during the lead-in cannot resolve an arm/head
            # overlap while inverted. Re-solve the two palms in that case.
            head_contact=any(i["code"]=="lower_surface" and
                             {i["role"],i["component"]} in ({"head","arm.L"},{"head","arm.R"})
                             for i in initial["issues"])
            for variant in ((3,4) if head_contact else (1,2)):
                remember(ad.action,source)
                restore(r)
                candidate=generate_fit(r,seq,options,variant=variant)
                report=check()
                candidates.append((candidate,report))
                approved=assess(report)
                if approved:break
        index=len(candidates)-1 if approved else 0
        ad.action,chosen=candidates[index]
        attempts[index]["selected"]=True
        scene=bpy.context.scene
        scene.frame_start,scene.frame_end=chosen["frames"]
        scene.frame_set(scene.frame_start)
        for a,_ in candidates:
            if a!=ad.action:
                a.use_fake_user=False
                if not a.users:bpy.data.actions.remove(a)
        return chosen,attempts
    partial=False
    if seq[0]["motion"]=="weight" and initial["coverage"]["missing"]:
        from shoulder_fit import missing_shift_only,support_trace,isolated_arms
        partial=(not (options or {}).get("held_items") and missing_shift_only(initial)
                 and bool(initial["issues"])
                 and all(i["code"] in ("limb_surface","lower_surface") for i in initial["issues"]))
    if (seq[0]["motion"] in gestures.ACTIONS|{"walk","stand","nod","reach"} and
            (not initial["coverage"]["missing"] or partial) and
            any(i["code"] in {"sole_patch","mesh_strain","fit_surface","lower_surface","sole_depth","acceleration",
                              "limb_surface","foot_slide","chain_stretch","held_cross"} or
                i["component"]=="knee_flexion" for i in initial["issues"])):
        remember(original,source)
        caps=[]
        trials=(list(alternatives(r,initial)) if seq[0]["motion"]=="walk" else
                [dict(outward=.10),dict(outward=.19)] if any(
                    i["code"] in ("fit_surface","limb_surface","lower_surface") for i in initial["issues"]) else [])
        if (r.obj.get("hm_auto_rig") and seq[0]["motion"] in gestures.ACTIONS|{"stand","nod","reach"}
                and any({i["role"],i["component"]}=={"thigh.L","thigh.R"} and i["code"]=="lower_surface"
                        for i in initial["issues"])):
            trials=[dict(stance=.028),dict(stance=.048),dict(stance=.048,outward=.10)]
        if seq[0]["motion"] in gestures.ACTIONS:
            knee=any(i["component"]=="knee_flexion" and i.get("angle_deg",0)<0 for i in initial["issues"])
            if knee:trials.insert(0,dict(extension=.978))
            from shoulder_fit import bilateral_compression
            if (seq[0]["motion"]=="angry" and not initial.get("hand_attachments")
                    and bilateral_compression(r,initial,bpy.context.scene.objects,("index1","index2"))):
                trials.append(dict(index_gain=.76))
            if shoulder_strain(r,initial) and all("clavicle."+s in r.names for s in SIDES):
                trials.extend(dict(outward=offset,shoulder_drop=deg,extension=.978 if knee else .996)
                              for offset,deg in ((.17,11.),(.12,14.),(.17,17.)))
            if shoulder_strain(r,initial) and initial.get("shoulder_contour"):
                from shoulder_contour import cap_trials
                caps=list(cap_trials(r,initial,knee))
            trials.extend(collar_trials(r,initial,knee))
            from shoulder_fit import roll_trials
            if shoulder_strain(r,initial):
                trials.extend(roll_trials(r,initial,knee,seq[0]["motion"]))
        if trajectory is not None:
            from shoulder_fit import socket_trials
            for trial in socket_trials(r,initial,bpy.context.scene.objects,seq[0]["motion"]):
                if trial.get("tilt_support") and trial["arm_roll"]>=-17.5:
                    trials.append(dict(trial,settle_tilt=True))
                if seq[0]["motion"]=="explain" and not initial.get("hand_attachments"):
                    trials.extend(dict(trial,wrist_follow=amount) for amount in (7.,5.,3.))
                trials.append(trial)
        if partial:
            trials=[t for t in trials if t.get("socket") and
                    set(t)<={"socket","outward","forearm_out","arm_roll"}]
            if trials:
                support=support_trace(r,trajectory)
                if support is None:return initial,attempts
        if not trials:return initial,attempts
        restore(r)
        reference=None
        fitted_cap=None
        rest_path=None
        while trials:
            settings=trials.pop(0)
            if settings.get("head_clearance") and r.obj.pose.bones[r.names["head"]].location.length>1.e-7:
                continue
            if (settings.get("cap") or settings.get("socket")) and any(
                    r.obj.pose.bones[r.names["upper_arm."+s]].location.length>1.e-7 for s in SIDES):
                continue
            candidate=generate_fit(r,seq,options,**settings)
            if seq[0]["motion"] in gestures.ACTIONS or settings.get("socket"):
                # A failed probe can reject a candidate. It can never approve one.
                a,b=initial["frames"]
                probe_times=(a,(a+b)//2,b)
                if (settings.get("shoulder_yaw") or settings.get("arm_roll")) and any(row["code"]=="mesh_strain" for row in initial["issues"]):
                    worst=max((row for row in initial["issues"] if row["code"]=="mesh_strain"),
                              key=lambda row:row["value"])["frame"]
                    probe_times=tuple(dict.fromkeys((*probe_times,math.floor(worst),math.ceil(worst))))
                if any(inspect(r,constraints=options,style=style,meshes=True,frame_range=(f,f))["issues"]
                       for f in probe_times):
                    if options.get("grip_slots") and settings.get("carry_turn") and not settings.get("slot_turn"):
                        from held_items import slot_trials
                        # Preserve priority for every unmodified grip candidate.
                        trials.extend(dict(settings,slot_turn=turn) for turn in slot_trials(r,options,probe_times))
                    remember(candidate,source)
                    restore(r)
                    continue
            tracking=bool(settings.get("arm_roll") or settings.get("socket") or settings.get("cap"))
            alternative=[] if tracking else None
            second=check(alternative)
            attempts[-1]["lost_checks"]=lost_checks(initial,second)
            if not second["issues"] and not attempts[-1]["lost_checks"] and (
                    not partial and not second["coverage"]["missing"] or
                    partial and isolated_arms(initial,second,support,support_trace(r,alternative))):
                eligible=True
                if tracking:
                    from shoulder_fit import path_change
                    change=path_change(trajectory,alternative,initial["body_profile"],settings)
                    if settings.get("squat_support") and change["accepted"]:
                        # The rest-axis pass is an independent read-only veto.
                        # It must never supply angles for the generated motion.
                        depth=max(abs(a[1][0].z-b[1][0].z) for a,b in zip(trajectory,alternative))
                        screen=inspect(r,constraints=options,style=style,meshes=True,
                                       leg_rest_axes=not bool(r.leg_profile),comparison_times=times)
                        legs=screen["coverage"].get("leg_reference",{})
                        change.update(max_depth_change_mm=depth*1000,leg_screen={
                            k:legs.get(k) for k in ("basis","status","compared","expected")})
                        change["accepted"]=bool(change["accepted"] and depth<=.00025 and
                            not screen["coverage"]["missing"] and not screen["issues"] and
                            legs.get("status")=="complete" and
                            legs.get("compared")==legs.get("expected")==8*len(trajectory))
                    if settings.get("cap"):
                        from shoulder_contour import improved,peak,smoother,slope_trials
                        change["contour_improved"]=improved(initial,second,reference[1])
                        change["contours"]=[initial.get("shoulder_contour"),second.get("shoulder_contour")]
                        change["compared_to"]=reference[1].get("shoulder_contour")
                        change["accepted"]=change["accepted"] and change["contour_improved"]
                        if fitted_cap:
                            change["slope_improved"]=smoother(fitted_cap[1],second)
                            change["accepted"]=change["accepted"] and change["slope_improved"]
                    if rest_path is not None:
                        from shoulder_fit import rest_change
                        diff=rest_change(reference[1],second,rest_path,alternative)
                        change.update(rest=diff,accepted=change["accepted"] and diff["accepted"])
                    attempts[-1]["arm_change"]=change
                    eligible=change["accepted"]
                if eligible:
                    if partial:
                        # The saved action must still report the unmeasured shift.
                        meta=action_meta(r)
                        meta["body_fit"]["partial_fit"]="arms_only_unmeasured_shift"
                        candidate["hm_metadata"]=json.dumps(meta,separators=(",",":"))
                        attempts[-1]["partial_fit"]=meta["body_fit"]["partial_fit"]
                    if (settings.get("socket") and (partial or seq[0]["motion"] in ("stand","nod","breathe","adjust"))
                            and not settings.get("head_clearance") and not initial.get("hand_attachments") and rest_path is None):
                        from shoulder_fit import rest_trials
                        reference=(candidate,second)
                        rest_path=alternative
                        trials=list(rest_trials(initial["body_profile"],seq[0]["motion"]))
                    elif not caps:return second,attempts
                    elif reference is None:
                        reference=(candidate,second)
                        trials=list(caps)
                    elif fitted_cap or peak(second,"step_mm")<=peak(reference[1],"step_mm"):
                        return second,attempts
                    else:
                        # Keep both the ordinary and first valid fitted takes
                        # until a flatter contour passes the entire inspection.
                        fitted_cap=(candidate,second)
                        trials=list(slope_trials(initial,seq[0]["motion"],knee))
            remember(candidate,source)
            restore(r)
        if fitted_cap:reference=fitted_cap
        if reference is not None:
            original,initial=reference
            next(a for a in attempts if a["action"]==original.name)["restored_reference"]=True
        ad.action=original
        scene=bpy.context.scene
        scene.frame_start,scene.frame_end=initial["frames"]
        scene.frame_set(scene.frame_start)
    return initial,attempts
