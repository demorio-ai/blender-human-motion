"""Two flights around a measured double-palm support, in the actor's rest axes."""
import json
import math
from bisect import bisect_right
import bpy
import numpy as np
from mathutils import Vector
from animation import curves, write_rotation
from body_profile import geometry, skin_groups, skinned
from body_motion import action_for, ease
from character import store
from contact import coords, transform
from controls import fingers, finger_axis
from rig import Pose, rotate, alignment, unit, solve_limb, clamp, SIDES, DIGITS

def project_wrist(r,p,side,limits):
    # Preserve forearm roll. Shortest-arc correction on the wrist's actual bend axes.
    from audit import hand_angles,FAMILIES
    flex,dev,_=hand_angles(r,p,side)
    def constrain(x,key):
        if key not in limits:return x
        lo,hi=limits[key]
        guard=min(.4,.12*(hi-lo))
        lo+=guard
        hi-=guard
        zone=min(2.,.4*(hi-lo))
        def soft(x):return max(0.,x)+max(0.,zone-abs(x))**2/(4*zone)
        return x+soft(lo-x)-soft(x-hi)
    ref=FAMILIES["wrist"]["reference"]
    radius=math.hypot(flex/abs(ref["flexion"][int(flex>=0)]),
                      dev/abs(ref["deviation"][int(dev>=0)]))
    # A smooth bend near the boundary avoids snapping to a hard angle limit.
    # An explicit tighter envelope already restricts both axes.
    allowed=math.hypot(*(max(abs(v)/abs(ref[axis][int(v>=0)]) for v in limits.get("wrist_"+axis,ref[axis]))
                         for axis in ("flexion","deviation")))
    if allowed>1. and radius>.58:
        ratio=(.58+.24*math.tanh((radius-.58)/.24))/radius
        flex*=ratio
        dev*=ratio
    elif not {"wrist_flexion","wrist_deviation"}.intersection(limits):return
    f=math.radians(constrain(flex,"wrist_flexion"))
    d=math.radians(constrain(dev,"wrist_deviation"))
    role="hand."+side
    arm=p.parent_delta(role)
    long,norm,radial=r.palm_axes(side)
    target=arm @ ((long*math.cos(f)+norm*math.sin(f))*math.cos(d)+radial*math.sin(d))
    q=p.delta(role)
    p.set_delta(role,(q@long).rotation_difference(target) @ q)

def sat(x):return min(1.,max(0.,x))
def s(t,a,b):return ease((t-a)/(b-a))
def window(t,a,b,c,d):return s(t,a,b)*(1-s(t,c,d))
def cubic(a,b,va,vb,t):
    return a+(b-a)*t*t*(3-2*t)+((1-t)*va-t*vb)*t*(1-t)
class Track:
    def __init__(self,pts):
        p=np.asarray(pts,dtype=float)
        self.t=p[:,0].tolist()
        self.a=p[:,1:]
        dt=np.diff(p[:,0])
        velocity=np.diff(self.a,axis=0)/dt[:,None]
        v=np.zeros_like(self.a)
        for i in range(1,len(v)-1):
            a,b=velocity[i-1],velocity[i]
            w=dt[i-1]/(dt[i-1]+dt[i])
            z=a*w+b*(1-w)
            v[i]=np.where(a*b>0,np.sign(z)*np.minimum(abs(z),2*np.minimum(abs(a),abs(b))),0)
        self.v=v
    def __call__(self,t):
        j=max(0,min(len(self.t)-2,bisect_right(self.t,t)-1))
        h=self.t[j+1]-self.t[j];u=sat((t-self.t[j])/h)
        return cubic(self.a[j],self.a[j+1],self.v[j]*h,self.v[j+1]*h,u).tolist()
# Absolute pitch of pelvis, upper chest, gaze. Time in seconds.
torso=Track([
(0,0,-1,0),(.23,1.2,1.6,1.9),(.51,-3,-4,0),(.77,-19,-30,-4),(.847,-17,-26,0),
(.95,-5,-7,10),(1.045,16,22,40),(1.10,33,45,65),(1.2,61,79,108),(1.30,89,111,148),
(1.395,122,148,197),(1.49,148,175,230),(1.58,173,189,241),(1.675,209,209,251),
(1.765,241,234,256),(1.85,270,257,275),(1.93,305,292,313),(2.,321,311,335),
(2.08,324,316,343),(2.15,326,320,349),(2.31,341,338,356),(2.52,357,356,360),
(2.71,362,363,363),(2.94,360,359.6,359),(3.25,360,360,360)])
# Absolute line of thigh and shank. Shoe delta from rest.
legs=Track([
(0,5,-6,0),(.25,4.5,-5,0),(.51,12,-11,0),(.72,42,-20,0),(.83,56,-21,0),(.9,58,-19,0),
(.985,53,-8,0),(1.046,46,9,0),(1.10,44,26,6),(1.20,50,38,11),(1.29,66,55,22),
(1.395,99,91,54),(1.49,131,124,87),(1.578,174,168,130),(1.68,235,229,193),
(1.76,279,272,237),(1.84,321,310,285),(1.904,352,334,329),(1.945,365,339,346),(2.027,387,336,360),
(2.09,399,335,360),(2.15,400,336,360),(2.34,380,341,360),(2.55,366,353,360),
(2.69,364,355,360),(2.94,365.6,353.9,360),(3.25,365,354,360)])
# Global upper arm pitch, flexion, lateral spread at upper/lower, clavicle lift, roll.
arms=Track([
(0,-7,15,.38,.20,0,0),(.22,1,18,.36,.18,1,2),(.47,43,20,.30,.10,3,14),
(.60,5,16,.34,.16,0,6),(.76,-69,12,.40,.16,-3,-5),(.837,-60,15,.39,.15,-1,-4),
(.93,4,24,.37,.19,2,6),(1.015,80,19,.32,.11,13,24),(1.103,162,12,.39,.12,31,32),
(1.18,227,8,.56,.37,42,44),(1.295,286,6,.52,.36,47,62),(1.40,316,5,.56,.20,49,73),
(1.49,348,10,.626,.15,57,76),(1.565,357,9,.626,.15,57,78),(1.675,371,8,.626,.15,56,80),
(1.76,401,6,.44,.21,46,60),(1.85,436,8,.40,.20,39,42),(1.94,477,10,.37,.15,22,24),
(2.03,480,14,.36,.20,14,12),(2.15,451,20,.42,.22,5,3),(2.38,405,18,.43,.16,3,4),
(2.68,347,12,.41,.16,0,1),(2.99,357,18,.38,.20,0,0),(3.25,353,15,.38,.20,0,0)])
TA,TB,TC,TD=1.025,1.5,1.65,1.9416666666666667

def bake(r,profile,root,seq,options,floor,fps,variant=0):
    scene=bpy.context.scene
    duration=3.25/seq[0].get("speed",1.)
    frames=round(duration*fps)
    divisions=max(1,math.ceil(120/fps))
    count=divisions*frames
    rate=count/3.25
    if not 20<=frames<=3600 or not 24<=fps<=120 or not .75<=seq[0].get("speed",1.)<=1.25:
        raise ValueError("バク転は24～120 fps、速度は0.75～1.25で試してください")
    required=["spine","neck","chest",*(k+"."+s for s in SIDES for k in ("clavicle","toe")),
              *(d+str(n)+"."+s for s in SIDES for d in DIGITS for n in (1,2,3))]
    r.require(required)
    bones=r.obj.data.bones
    bs=r.obj.pose.bones
    # Use only direct, oriented links along the confirmed spine. Never animate
    # a control or a twist chain inferred merely from a similar name.
    link=bones[r.names["chest"]]
    spine=[link.name]
    while link.parent and link.name!=r.names["spine"]:
        link=link.parent
        spine.insert(0,link.name)
    if spine[0]!=r.names["spine"] or len(spine)>5:
        raise ValueError("背骨の連鎖を確認してください")
    for n in spine[1:-1]:
        b=bs[n]
        if (n in r.names.values() or n in r.helper or not b.bone.use_deform or any(b.lock_rotation)
                or any(not c.mute and c.influence and c.type!="LIMIT_ROTATION" for c in b.constraints)
                or r.obj.animation_data and any(not d.mute and d.data_path.startswith(b.path_from_id()+".")
                                                  for d in r.obj.animation_data.drivers)):
            raise ValueError("途中の背骨の制御を確認してください "+n)
    for side in SIDES:
        if r.palm_reference(side)!="pinky1":raise ValueError("両手の向きと指の対応を確認してください")
        for a,b in (("clavicle","upper_arm"),("foot","toe")):
            if bones[r.names[a+"."+side]] not in bones[r.names[b+"."+side]].parent_recursive:
                raise ValueError("支持用ボーンの親子関係を確認してください "+a)
    parts=geometry(r)
    groups=[(o,skin_groups(r,o)) for o in skinned(r) if not o.hide_render]
    for key in ["head",*(k+"."+s for s in SIDES for k in ("foot","hand","digits"))]:
        if key not in parts or len(parts[key])<3:
            raise ValueError("バク転の外形計測に必要なスキンがありません "+key)
    limits=options.get("character_limits",{})
    adapt=bool(r.obj.get("hm_auto_rig"))
    scale=profile["m_per_local_up"]
    ground=(floor-r.obj.matrix_world.translation.z)*scene.unit_settings.scale_length/scale
    X,Y,Z=r.left,-r.front,r.up
    rx=lambda deg:rotate(X,-deg)
    home=r.point("hips")
    sides=(("L",1),("R",-1))
    arm={k:v["arm_m"]/scale for k,v in profile["sides"].items()}
    leg=min(v["leg_m"] for v in profile["sides"].values())/scale
    head=profile["head_span_m"]/scale
    chain=leg+sum(arm.values())*.5+profile["torso_m"]/scale
    START=home.dot(Y)
    HAND=START+.95*chain
    FINISH=START+1.94*chain
    def yz(v):return np.array((v.dot(Y),v.dot(Z)))
    shoes={k:parts["foot."+k]-np.array(r.point("foot."+k)) for k in SIDES}
    def depth(k,q):return float(-(shoes[k] @ np.array(q.inverted() @ Z)).min())
    heel=np.mean([profile["sides"][s]["sole_m"]/scale for s in SIDES])
    toe=np.mean([-(v @ np.array(Y)).min() for v in shoes.values()])
    def roll(P):
        return heel*math.sin(math.radians(P))-toe*(1-math.cos(math.radians(P))) if 180<P<360 else 0.
    def at(t):return round(t*rate)/rate
    start,plant,push,land=map(at,(TA,TB,TC,TD))
    # Shift trunk rotation into the pelvis and legs together. This keeps the
    # thigh angle and the torso's intervertebral rotation unchanged.
    def bump(v):
        return max(0.,v)+max(0.,2.-abs(v))**2/8.
    lo,hi=limits.get("head_pitch",[-45.,55.])
    lead=clamp(55.25+lo,0.,22.)
    short=clamp((head/min(arm.values())-.40)/.14,0.,1.)
    # Retry only on actual head/arm contact, keeping the original timings
    # and recalibrating the palms rather than sliding a planted hand.
    relief,outward={3:(18.,.15),4:(14.,.18)}.get(variant,(0.,0.))
    shoulder={s:0. for s in SIDES}
    pitch={s:1. for s in SIDES}
    tilt={s:4. for s in SIDES}
    thumb={s:16. for s in SIDES}
    index={s:0. for s in SIDES}
    head_clearance=0.
    entry,release=1.23,1.805
    def raw(t):
        B,C,H=torso(t)
        T,S,P=legs(t)
        A,E,W,V,K,Q=arms(t)
        lift=lead*window(t,1.222,1.48,1.555,1.765)
        B+=lift
        C+=lift
        T+=lift
        S+=lift
        P+=lift
        H=H-bump(H-C+lo+.45)+bump(C-H-hi+.45)
        restwide=1-s(t,.9,1.125)+s(t,2.2,2.53)
        clear=window(t,1.66,1.817,1.934,2.099)
        W+=.125*restwide+.46*clear
        V+=.158*restwide+.38*clear
        if adapt:
            A-=15.*clear
            close=(.71,.32,.0,.32,.0)[variant]
            W-=.30*restwide*close+.22*clear
            V-=.25*restwide*close+.22*clear
        K-=19.*clear
        Q+=.85*window(t,1.225,1.402,1.529,1.74)
        A+=21.8*window(t,1.2,1.433,1.478,1.86)
        diff=T-B-46
        B+=.5*(diff+math.sqrt(diff*diff+64))
        p=Pose(r)
        p.set_delta("hips",rx(B))
        for j,n in enumerate(spine):
            target=rx(B+(C-B)*(j+1)/len(spine))
            par=p.transform(r.parents[n])[1] @ r.rot[r.parents[n]].inverted()
            p.q[n]=(par @ r.rot[n]).inverted() @ target @ r.rot[n]
            p.cache.clear()
        p.set_delta("neck",rx(C+(H-C)*.46))
        p.set_delta("head",rx(H))
        palm=window(t,1.23,1.475,1.655,1.805)
        air=window(t,1.03,1.38,1.77,2.11)
        for side,sign in sides:
            d="."+side
            out=X*sign
            for a,b,u in (("thigh","shin",T),("shin","foot",S)):
                rest=r.point(b+d)-r.point(a+d)
                direction=unit(rx(u) @ -Z+out*.022)
                p.set_delta(a+d,alignment(rest,Y,direction,rx(u) @ Y))
            p.set_delta("foot"+d,rx(P))
            p.set_delta("toe"+d,rx(P))
            elevation=(K+(57.-K)*palm)*.79 if adapt else K
            release_shoulder=window(t,1.05,1.295,1.696,1.94) if adapt and relief else 0.
            elevation-=relief*release_shoulder
            collar=rx(C) @ rotate(-Y,sign*(elevation+shoulder[side]*palm))
            p.set_delta("clavicle"+d,collar)
            upper,fore,hand=("upper_arm"+d,"forearm"+d,"hand"+d)
            u=r.point(fore)-r.point(upper)
            v=r.point(hand)-r.point(fore)
            asym=min(.08,(max(arm.values())-arm[side])/arm[side])*palm
            ua=unit(rx(A) @ -Z+out*(W-1.4*asym))
            la=unit(rx(A+E) @ -Z+out*(V-2.*asym))
            q1=rotate(ua,sign*Q) @ alignment(u,-Y,ua,rx(A) @ -Y)
            p.set_delta(upper,q1)
            q2=(q1@v).rotation_difference(la) @ q1
            p.set_delta(fore,q2)
            long,normal,_=r.palm_axes(side)
            towards=unit(-Y+out*.14+Z*math.tan(math.radians(pitch[side])))
            qh=rotate(Y,tilt[side]*sign) @ alignment(long,normal,towards,-Z)
            def ramp(x):return max(0.,x)+max(0.,3-abs(x))**2/12
            if adapt:
                # Construct a planar support in hand coordinates, then back-solve
                # the forearm. Preserve elbow opening by distributing the swing.
                phase=window(t,1.170,1.488,1.663,1.906)
                _,_,radial=r.palm_axes(side)
                bend_angle=min(50.+6.*short,-limits.get("wrist_flexion",[-52])[0]-1.)
                straight=alignment(long,normal,unit(-Y+out*.20-Z*.058),-Z)
                aim=straight @ rotate(radial,-sign*bend_angle)
                arm_dir=unit(aim @ v)
                upper_dir=unit(arm_dir+out*(.50+short*.17)+Y*.40)
                desired=(q1@u).rotation_difference(upper_dir) @ q1
                q1=q1.slerp(desired,phase)
                q2=q2.slerp(aim,phase)
                # Keep the swing continuous near full shoulder elevation.
                swing=(collar@u).rotation_difference(q1@u) @ collar
                q1=q1.slerp(swing,.12)
                if release_shoulder:
                    axis=q1@u
                    q1=axis.rotation_difference(unit(axis)+out*(outward*release_shoulder)) @ q1
                p.set_delta(upper,q1)
                p.set_delta(fore,q2)
                p.set_delta(hand,q2 @ (aim.inverted()@qh).slerp(rotate(radial,0.),1.-phase))
            else:
                qh=rx(ramp(A+E-396.)-ramp(380.-A-E)) @ qh
                p.set_delta(hand,q2.slerp(qh,window(t,entry,1.475,1.655,release)))
                project_wrist(r,p,side,limits)
            curls={dig:.205*(1-air)+(-.425 if dig!="thumb" else -.05)*air for dig in DIGITS}
            fingers(p,side,"relax",.65,t/3.25,curls=curls)
            for dig in ("index","middle","ring","pinky"):
                p.joint(dig+"2"+d,finger_axis(r,dig,2,side),18.65-19.8*air)
                p.joint(dig+"3"+d,finger_axis(r,dig,3,side),12.-22.*air)
            p.set_delta("index1"+d,rotate(X,index[side]*palm) @ p.delta("index1"+d))
            p.set_delta("thumb1"+d,rotate(Y,sign*thumb[side]*palm) @ p.delta("thumb1"+d))
        return p

    # Sample the actual evaluated hands, including active limit constraints.
    # Only pose channels used by the solve are touched, then restored in a finally.
    def probe(t):
        p=raw(t)
        for n,q in p.q.items():
            b=bs[n]
            if b.rotation_mode=="QUATERNION":b.rotation_quaternion=q
            elif b.rotation_mode=="AXIS_ANGLE":
                axis,angle=q.to_axis_angle()
                b.rotation_axis_angle=(angle,*axis)
            else:b.rotation_euler=q.to_euler(b.rotation_mode)
        root.location=Vector((0,0,0))
        bpy.context.view_layer.update()
        graph=bpy.context.evaluated_depsgraph_get()
        inv=r.obj.matrix_world.inverted()
        bottom={}
        for ob,ids in groups:
            skin=ob.evaluated_get(graph)
            if len(skin.data.vertices)!=len(ob.data.vertices):raise ValueError("支持面の頂点数が変わります")
            pts=transform(inv@skin.matrix_world,coords(skin.data)) @ np.array(Z)
            bottom["skin"]=min(bottom.get("skin",math.inf),float(pts.min()))
            for key in ("head","hand.L","hand.R","digits.L","digits.R"):
                if key in ids:bottom[key]=min(bottom.get(key,math.inf),float(pts[ids[key]].min()))
        if len(bottom)<6:raise ValueError("頭・手の表示状態と支持面を確認してください")
        z=sum(p.point("hand."+k).dot(Z) for k in SIDES)*.5
        return {k:(v-z)*scale for k,v in bottom.items()}

    def calibrate():
        mid=(plant+push)/2
        # Bring fingertips and palm skin to the same plane, independently per side.
        best={k:(math.inf,None) for k in SIDES}
        for lift in ((0.,10.) if adapt else (0.,6.,10.,14.,18.)):
            for angle in ((-10.,-6.,-3.,0.,3.,6.,10.) if adapt else (0.,2.,3.,4.,5.)):
                for bank in ((-12.,-6.,0.,6.,12.) if adapt else (1.,3.,4.,5.,6.,7.)):
                    for k in SIDES:index[k],pitch[k],tilt[k]=lift,angle,bank
                    samples=[probe(t) for t in ((mid,) if adapt else (plant,mid,push))]
                    if adapt:
                        from audit import hand_angles
                        pose=raw(mid)
                    for k in SIDES:
                        values=[a[key+"."+k] for a in samples for key in ("digits","hand")]
                        error=max(values)-min(values)
                        score=error+.000025*(abs(bank-3.)+abs(angle-1.)+lift*.3)
                        if adapt:
                            for name,value in zip(("wrist_flexion","wrist_deviation"),hand_angles(r,pose,k)):
                                if name in limits:
                                    lo,hi=limits[name]
                                    score+=max(0.,lo+.15-value,value-hi+.15)
                        if score<best[k][0]:best[k]=(score,(lift,angle,bank))
        for k in SIDES:index[k],pitch[k],tilt[k]=best[k][1]
        def gap(k,out):return min(out["digits."+k],out["hand."+k])
        def envelope():
            samples=[probe(t) for t in (plant,mid,push)]
            return {k:min(a[k] for a in samples) for k in samples[0]}
        for _ in range(4):
            a=envelope()
            high=max(SIDES,key=lambda k:gap(k,a))
            def delta(out):return gap(high,out)-gap("L" if high=="R" else "R",out)
            if abs(delta(a))<.00018:break
            shoulder[high]+=2.
            grad=(delta(envelope())-delta(a))*.5
            shoulder[high]-=2.
            if abs(grad)<1.e-5:break
            shoulder[high]=clamp(shoulder[high]-delta(a)/grad,-10.,13.)
        samples=[probe(float(t)) for t in np.linspace(plant,push,9)]
        low=min(gap(k,a) for a in samples for k in SIDES)
        # Groups based on the largest weight can omit a few vertices near
        # seams. Account for the entire skin within the remaining palm budget.
        correction=max(0.,low-min(a["skin"] for a in samples))
        margin=.001*profile["fit"]["palm_tolerance_mm"]-.0004
        free=max(0.,margin-max(a["hand."+k]-low for a in samples for k in SIDES))
        low-=min(free,correction)
        return (.00032-low)/scale,min(a["head"]-low+.00032 for a in samples)
    watched=[bs[n] for n in raw(0.).q]
    saved=[(b,b.rotation_quaternion.copy(),b.rotation_euler.copy(),tuple(b.rotation_axis_angle)) for b in watched]
    loc=root.location.copy()
    try:
        palm_height,head_clearance=calibrate()
        # Long angular returns require more time, while preserving push-off.
        supported=raw(push)
        from audit import hand_angles
        bend=max(math.hypot(*hand_angles(r,supported,k)[:2]) for k in SIDES)
        release+=.046*ease((bend-37.)/13.)
        entry+=.045*ease((bend-37.)/13.)
    finally:
        for b,q,e,aa in saved:
            b.rotation_quaternion=q
            b.rotation_euler=e
            b.rotation_axis_angle=aa
        root.location=loc
        bpy.context.view_layer.update()

    def relative(t):
        p=raw(t)
        P=legs(t)[-1]
        foot=np.mean([np.array([roll(P),depth(k,rx(P))])-yz(p.point("foot."+k)-home) for k in SIDES],axis=0)
        wrist=np.mean([yz(p.point("hand."+k)-home) for k in SIDES],axis=0)
        return p,foot,wrist

    def anchor(t,n):
        p,foot,wrist=relative(t)
        if n==1:return np.array([HAND,palm_height])-wrist
        return foot+np.array([START if n==0 else FINISH,0])

    def balance(p):
        # Kinematic trajectory proxy using measured joint centres and head size.
        def mid(k):return (p.point(k+".L")+p.point(k+".R"))*.5
        control=p.point("head")+p.delta("head") @ (Z*.456*head+Y*.076*head)
        return yz(.225*p.point("chest")+.045*mid("foot")+.115*mid("shin")+.15*control+
                  .07*mid("forearm")+.045*mid("hand")-.65*home)

    flights=[]
    for j,(a,b) in enumerate(((start,plant),(push,land))):
        flights.append((a,b,anchor(a,j)+balance(relative(a)[0]),anchor(b,j+1)+balance(relative(b)[0])))

    def free(t,p,j):
        a,b,v,w=flights[j]
        center=v+(w-v)*((t-a)/(b-a))
        center[1]+=.5*(9.81/scale)*(t-a)*(b-t)*(frames/(3.25*fps))**2
        pos=center-balance(p)
        for tau,event,time in ((t-a,j,.105 if adapt else .036),(b-t,j+1,.05 if adapt else .025)):
            if tau<time:
                pull=anchor(t,event)-pos
                pos+=(1.-tau/time)**3*pull
                if adapt and event in (0,2):
                    # Brake horizontally before the first sole points reach the floor.
                    pos[0]+=(1.-ease(tau/time)-(1.-tau/time)**3)*pull[0]
        return pos

    def pose(t):
        p,foot,wrist=relative(t)
        if t<=start:y,z=foot+np.array([START,0])
        elif t<plant:y,z=free(t,p,0)
        elif t<=push:y,z=np.array([HAND,palm_height])-wrist
        elif t<land:y,z=free(t,p,1)
        else:y,z=foot+np.array([FINISH,0])
        wt=1-s(t,start,start+.092)+s(t,land-.09,land)
        if wt:
            for side in SIDES:
                roles=tuple(k+"."+side for k in ("thigh","shin","foot"))
                q=p.delta(roles[2])
                diff=p.point(roles[2])-home
                P=legs(t)[-1]
                adjust=Y*float(foot[0]+diff.dot(Y)-roll(P))
                target=p.point(roles[2])-adjust*wt+Z*float(depth(side,q)-foot[1]-diff.dot(Z))*wt
                solve_limb(p,roles,target,rx(legs(t)[0])@-Y,Y)
                p.set_delta(roles[2],q)
                p.set_delta("toe."+side,q)
        clearance=.00027/scale*(1-s(t,start,1.21)+s(t,1.8,land))
        return p,Y*float(y-home.dot(Y))+Z*float(z+ground+clearance-home.dot(Z))

    action=action_for(r,"Fit · handspring")
    scene.frame_start,scene.frame_end=1,frames+1
    fit=dict(floor_z=floor,steps=0,translation_bone=root.name,duration=frames/fps,
             support_position_m=(HAND-START)*scale,travel_m=(FINISH-START)*scale,
             hand_interval_frames=[1+round(t*rate)/divisions for t in (plant,push)],
             palm_height_m=palm_height*scale,shoulder_deg=shoulder,pitch_deg=pitch,
             tilt_deg=tilt,thumb_deg=thumb,index_deg=index,torso_lead_deg=lead,probe_head_gap_m=head_clearance)
    if adapt:fit.update(support_variant=variant)
    if adapt and relief:fit.update(shoulder_relief_deg=relief,upper_arm_outward=outward)
    store(fit,options,profile)
    meta=dict(version=2,body_fit=fit,sequence=seq,frames={})
    prev={}
    for i in range(count+1):
        t=i/rate
        frame=1+i/divisions
        p,move=pose(t)
        for n,q in p.q.items():write_rotation(bs[n],q,frame,prev)
        root.location=r.rot[root.name].inverted() @ move
        root.keyframe_insert(data_path="location",frame=frame,group=root.name)
        if i%divisions==0:
            row=dict(motion="handspring",phase=i/count,event=0,dynamic=True,
                     contacts=list(SIDES) if t<=start or t>=2.03 else [])
            if plant<=t<=push:row["hand_support"]={k:floor for k in SIDES}
            meta["frames"][str(int(frame))]=row
    for curve in curves(action):
        keys=curve.keyframe_points
        for i,key in enumerate(keys):
            key.interpolation="BEZIER"
            slope=(keys[min(i+1,len(keys)-1)].co-keys[max(i-1,0)].co)*(1./6)
            key.handle_left_type=key.handle_right_type="FREE"
            if curve.data_path==root.path_from_id("location"):
                if i in (round(start*rate),round(push*rate)):
                    slope=(3*key.co-4*keys[i-1].co+keys[i-2].co)*(1./6)
                if i in (round(plant*rate),round(land*rate)):
                    slope=(-3*key.co+4*keys[i+1].co-keys[i+2].co)*(1./6)
            key.handle_left=key.co-slope
            key.handle_right=key.co+slope
        curve.update()
    action["hm_metadata"]=json.dumps(meta,separators=(",",":"))
    scene.frame_set(1)
    return action
