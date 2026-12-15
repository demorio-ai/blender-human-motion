import math
import json
from mathutils import Vector, Quaternion
from rig import SIDES, DIGITS, Pose, IDENTITY, alignment, clamp, project, rotate, signed_angle, solve_limb, unit
from clips import retarget,perform_clip
from intent import ANATOMY, LIBRARY, HOME
import performance
import measured_motion
import gesture_support
import standing

POLICY = json.loads((HOME/"motions/controller.json").read_text("utf8"))
PALM_PATH = {"forward":.72,"height":-.43,"lateral":.20,"pole_start":.28,"pole_out":.50,"advance_arc":.065,"clavicle":6}


def ease(t):
    t = clamp(t,0,1)
    return t*t*(3-2*t)


def digit_vector(r, digit, n, side):
    role = f"{digit}{n}.{side}"
    if n < 3:
        return r.point(f"{digit}{n+1}.{side}")-r.point(role)
    tail = r.obj.data.bones[r.names[role]].tail_local-r.point(role)
    # Some FBX rigs encode the terminal as a small transverse marker. Its tail
    # is not a fingertip. Continue the preceding shaft if the marker is sideways.
    prior = f"{digit}2.{side}"
    if prior in r.names:
        phalanx=r.point(role)-r.point(prior)
        if phalanx.length>1e-7 and (tail.length<1e-7 or tail.normalized().dot(phalanx.normalized())<.5):
            return phalanx
    return tail


def finger_axis(r, digit, n, side):
    v = digit_vector(r,digit,n,side)
    palm = r.palm_axes(side)[1]
    bend = palm if digit!="thumb" else unit(r.point("pinky1."+side)-r.point("thumb1."+side)) + palm*.55
    return unit(v.cross(bend))


def fingers(p, side, shape, weight, phase, *, curls=None,index_gain=1.):
    r = p.rig
    if not all(k+"."+side in r.names for k in ("index1","pinky1","middle1","hand")):
        return
    for i,digit in enumerate(DIGITS):
        if not all(f"{digit}{n}.{side}" in r.names for n in range(1,4)):
            continue
        curl = {"grip":.70,"fist":.94,"cross":.29,"head":.17,"point":POLICY["point_curl"],
                "surprise":.07,"palm_up":.13,"palm_down":.12,"open":.025,"pinch":.34}.get(shape,.22)
        if shape == "point" and digit in ("index","thumb"): curl = 0 if digit=="index" else .34
        if shape == "pinch" and digit in ("thumb","index"): curl = .69 if digit=="index" else .85
        if shape=="chin":
            curl={"thumb":.32,"index":.17,"middle":.57,"ring":.62,"pinky":.65}[digit]
        if shape=="cover":
            curl={"thumb":.26,"index":.23,"middle":.24,"ring":.27,"pinky":.30}[digit]
        if shape=="palm_up":
            curl={"thumb":.16,"index":.065,"middle":.095,"ring":.145,"pinky":.19}[digit]
        if shape=="fidget": curl = .22 + .18*math.sin(phase*9+i*.8)
        curl = .18+(curl-.18)*weight*(index_gain if digit=="index" else 1.)
        if curls is not None:curl=curls.get(digit,curl)
        if digit=="thumb":
            values = (28*curl,43*curl,52*curl)
        else:
            pip = 91*curl
            values = (69*curl,pip,pip*ANATOMY["fist_dip_pip_ratio"][digit])
        for n,deg in enumerate(values,1):
            p.joint(f"{digit}{n}.{side}",finger_axis(r,digit,n,side),deg)


def tip(p,digit,side):
    role = f"{digit}3.{side}"
    return p.point(role)+p.delta(role) @ digit_vector(p.rig,digit,3,side)


def pinch_tips(p,side,weight):
    r = p.rig
    contact = tip(p,"index",side).lerp(tip(p,"thumb",side),.30)
    for digit in ("index","thumb"):
        target = tip(p,digit,side).lerp(contact,weight)
        for _ in range(8):
            for n in (3,2,1):
                role = f"{digit}{n}.{side}"
                pivot = p.point(role)
                a,b = tip(p,digit,side)-pivot,target-pivot
                if min(a.length,b.length)<1e-5: continue
                if n==1:
                    change = a.rotation_difference(b)
                    step = .30 if digit=="thumb" else .12
                    change = IDENTITY.slerp(change,min(1,step/max(.001,change.angle)))
                else:
                    axis = p.parent_delta(role) @ finger_axis(r,digit,n,side)
                    change = rotate(axis,clamp(signed_angle(a,b,axis),-13,13))
                p.set_delta(role,change @ p.delta(role))
            if (tip(p,digit,side)-target).length<.001*r.height: break


def outside_thumb(p,side,tilt,spread):
    """Rotate about the knuckle-row and palm-normal axes in the hand frame."""
    role="thumb1."+side
    _,normal,radial=p.rig.palm_axes(side)
    sign=1 if side=="R" else -1
    parent=p.parent_delta(role)
    change=rotate(normal,-sign*spread) @ rotate(radial,sign*tilt)
    p.set_delta(role,parent @ change @ parent.inverted() @ p.delta(role))


def close_fist(p,side,weight,t,actor):
    # Fitted trajectories for the two bundled hand skins. The little finger
    # starts first. The thumb sweeps around the closing fingers and lands last.
    compact=actor=="female"
    tilt,spread=(27,24) if compact else (12,25)
    curls=(.94,.95,.94,.955,.994) if compact else (.94,.976,.972,1.016,1.039)
    adjusted={}
    for i,(digit,target) in enumerate(zip(DIGITS,curls)):
        u=weight+weight*(1-weight)*(-.65 if i==0 else .09*(i-1))
        adjusted[digit]=.18+(target-.18)*u
    fingers(p,side,"fist",weight,t,curls=adjusted)
    outside_thumb(p,side,tilt*weight+11*math.sin(math.pi*weight)**2,spread*weight)


def close_pinch(p,side,weight,t,actor):
    # Find one opposed end pose, then interpolate locally. Solving CCD on
    # every in-between can jump to a different branch when the pads meet.
    r=p.rig
    goal=Pose(r)
    fingers(goal,side,"pinch",1,t)
    pinch_tips(goal,side,1)
    outside_thumb(goal,side,0,-10.8 if actor=="female" else -2.5)
    fingers(p,side,"pinch",0,t)
    u=weight
    if u>.78:u=1-(1-u)*ease((.98-u)/.2)
    for digit in DIGITS:
        for i in (1,2,3):
            name=r.names[f"{digit}{i}.{side}"]
            p.q[name]=p.q[name].slerp(goal.q[name],u)
    p.cache.clear()


def orient_hand(p, side, desired_palm=None, desired_long=None, pointing=False):
    r = p.rig
    fore, hand = "forearm."+side,"hand."+side
    long, normal, _ = r.palm_axes(side)
    if pointing:
        # Aim along the knuckle chain, independent of the terminal bone roll.
        long = unit(r.point("index3."+side)-r.point("index1."+side))
    old = p.delta(hand)
    arm = unit(p.point(hand)-p.point(fore))
    aim = unit(desired_long) if desired_long is not None else unit(project(old @ long,unit(desired_palm)))
    if desired_palm is None:
        desired_palm = old @ normal
    target_normal = project(desired_palm,aim)
    if target_normal.length < .005:
        target_normal = project(r.up if abs(aim.dot(r.up))<.9 else r.left,aim)
    # Rotate the radius/ulna first. The wrist absorbs only the remaining direction change.
    twist = signed_angle(old @ normal,target_normal,arm)
    p.set_delta(fore,rotate(arm,clamp(twist,-80,80)) @ p.delta(fore))
    desired = alignment(long,normal,aim,target_normal)
    p.set_delta(hand,desired)


def share_palm_twist(p, side, style):
    """Use available elbow swivel to keep an explicit palm normal and wrist position."""
    from audit import hand_angles
    from elbow import rotate_arm_plane
    shoulder, elbow, wrist = (p.point(role+"."+side) for role in ("upper_arm","forearm","hand"))
    axis = unit(wrist-shoulder)
    if project(elbow-shoulder,axis).length < .012*p.rig.height:
        return
    limit = 19 * style
    excess = hand_angles(p.rig,p,side)[2]
    desired = clamp(excess,-limit,limit)
    if desired == excess:
        return
    # The mirror side and the rest orientation determine the sign of the response.
    rotate_arm_plane(p,side,axis,1)
    slope = (hand_angles(p.rig,p,side)[2]-excess+180)%360-180
    change = clamp((desired-excess)/slope,-24,24) if abs(slope)>.15 else 0
    rotate_arm_plane(p,side,axis,change-1)


def share_captured_forearm_twist(p,side,style):
    """Keep the offered palm in place as the elbow clears the clothed torso."""
    from audit import FAMILIES,hand_angles,twist
    r=p.rig
    wrist,forearm="hand."+side,"forearm."+side
    axial_limit=19*style
    angle=hand_angles(r,p,side)[2]
    excess=angle-clamp(angle,-axial_limit,axial_limit)
    if abs(excess)<=.05:
        return
    held=p.delta(wrist).copy()
    rest_axis=unit(r.point(wrist)-r.point(forearm))
    current=twist(p.parent_delta(forearm).inverted() @ p.delta(forearm),rest_axis)
    lo,hi=FAMILIES["forearm"]["reference"]["twist"]
    gain=clamp(excess,lo*style+1-current,hi*style-1-current)
    p.set_delta(forearm,p.delta(forearm) @ rotate(rest_axis,gain))
    p.set_delta(wrist,held)
    share_palm_twist(p,side,style)


ARM_GOALS = {
    # lateral (outward), anterior, superior displacement from shoulder, in arm lengths
    "palm_up":(.13,.61,-.48), "palm_down":(.16,.64,-.45),"open":(.22,.55,-.37),
    "point":(.05,.91,-.06), "reach":(.10,.90,-.20),"grip":(.03,.65,-.44),
    "pinch":(.12,.57,-.33),"balance":(.10,.88,-.22),"cross":(-.58,.43,-.44),"head":(-.21,.27,.38),
    "face":(-.12,.48,.20),"chin":(-.28,.35,.04),"belly":(-.23,.41,-.73),
    "shrug":(.45,.45,-.32),"surprise":(.25,.51,.08),"spread":(.89,.19,-.19),
    "low":(.02,.43,-.86),"fist":(.14,.34,-.73),"fidget":(.10,.50,-.65)
}


def cup_pad(r,side,pick=False):
    d=r.point("middle1."+side)-r.point("hand."+side)
    point=d*clamp(.97+8*(d.length/r.height-.061),.95,1.06)+r.palm_axes(side)[1]*(.016*r.height)
    if pick:
        # An inclined grip seats the rim nearer the knuckles. Long palms
        # need additional clearance at the base of the opposing thumb.
        reach=clamp((d.length/r.height-.0584)/.0097,0,1)
        long,normal,_=r.palm_axes(side)
        point+=(long*(.00230+.002*reach)+normal*.001)*r.height
    return point


# Hand-shell specific, in local finger order. Corrections to the tangent
# angle and axial roll are degrees. The middle pair are dimensionless slopes.
# These are fitted to the bundled cup and meshes, never anatomical bounds.
CUP_THUMB = {
    "male": ((-3.9,-.16,.96),(-.019,-.326),(-10.5,-1.9,.08)),
    "female": ((1.,0.,0.),(.12,-.08),(0.,0.,0.)),
}


def enclose(p,side,radius,amount,opening,center,articulated=False,profile=None):
    """Wrap each finger around the outside of a vertical cylinder in hand space.
    The thumb opposes the four fingers on the opposite tangent.
    """
    r=p.rig
    basis=p.delta("hand."+side)
    longitudinal,palmar,radial=r.palm_axes(side)
    center=center+palmar*radius
    # A tilted hand still closes around a vertical cup. Ignore the component
    # parallel to the cylinder when finding each finger's tangent.
    axis=unit(radial.lerp(unit(project(basis.inverted()@r.up,palmar)),amount))
    horizontal=unit(project(longitudinal,axis))
    for digit in DIGITS:
        if not all(f"{digit}{n}.{side}" in r.names for n in (1,2,3)):continue
        thumb=digit=="thumb"
        turn=-1 if thumb else 1
        for n in (1,2,3):
            role=f"{digit}{n}.{side}"
            phalanx=digit_vector(r,digit,n,side)
            start=r.point(role)-r.point("hand."+side) if n==1 else start+segment
            a=start-center
            x,y=a.dot(horizontal),a.dot(palmar)
            margin=(.009 if thumb else .0045)*r.height
            tangent=math.atan2(y,x)+turn*(math.pi/2+math.acos(clamp((radius+margin)/max(1e-7,math.hypot(x,y)),0,1)))
            if n==1 and not thumb:tangent-=math.radians(10)
            if n==1 and thumb:tangent=min(math.radians(93),tangent%math.tau+math.radians(3))
            if thumb and n==1:tangent+=math.radians((4 if articulated else 39)*opening)
            elif thumb:tangent+=math.radians((12 if articulated else 27)*opening)
            else:tangent-=math.radians(16*opening)
            if profile and n>1 and digit in ("ring","pinky"):
                # Curl the shorter fingertips towards the lower wall of the
                # sample cup. These are shell-specific pose adjustments.
                curl=5.6 if digit=="ring" else (13.5 if r.obj.get("hm_actor")=="female" else 10.)
                tangent+=math.radians(curl)
            if profile and thumb:tangent+=math.radians(profile[0][n-1])
            direction=horizontal*math.cos(tangent)+palmar*math.sin(tangent)
            if thumb:
                slope=profile[1] if profile else (.08,-.08)
                direction+=axis*slope[0 if n==1 else 1]
            elif profile:
                # Follow the tilt of the knuckle row instead of forcing all
                # four fingers into a horizontal plane around an upright cup.
                direction+=axis*longitudinal.dot(axis)*(.87 if n==1 else .15)
            segment=unit(direction)*phalanx.length
            parent=p.parent_delta(role)
            delta=(parent@phalanx).rotation_difference(basis@segment)@parent
            if profile and thumb:
                roll=profile[2][n-1]*(1 if side=="R" else -1)
                delta=rotate(basis@unit(segment),roll)@delta
            old=p.delta(role).copy()
            p.set_delta(role,old.slerp(delta,amount))
            if thumb and n==2:
                hinge=finger_axis(r,digit,n,side)
                if not articulated:axis=hinge
                rel=parent.inverted()@p.delta(role)
                v=rel@phalanx
                angle=math.degrees(math.atan2(v.dot(hinge.cross(phalanx)),v.dot(phalanx)))
                if angle<0:
                    p.set_delta(role,parent@rotate(hinge,-angle)@rel)


def approach_cup(root,goal,length):
    # A hard two-link limit snaps the elbow straight twice during the
    # approach. Match value and slope at the onset of the soft limit.
    arm=goal-root
    start=.965*length
    width=.030*length
    if arm.length<=start:return goal
    return root+arm.normalized()*(start+width*math.tanh((arm.length-start)/width))


def close_on_cup(p,side,radius,center,progress):
    """Compute a single opposed grasp, then close in parent space as the arm arrives."""
    r=p.rig
    long,normal,_=r.palm_axes(side)
    closed=Pose(r)
    inward=r.left if side=="R" else -r.left
    closed.set_delta("hand."+side,alignment(long,normal,unit(r.front-r.up*.215),inward))
    enclose(closed,side,radius,1,0,center,True,CUP_THUMB[r.obj["hm_actor"]])
    weight=ease((progress-.61)/.38)
    for digit in DIGITS:
        for n in range(1,4):
            name=r.names[f"{digit}{n}.{side}"]
            p.q[name]=p.q[name].slerp(closed.q[name],weight)
    p.cache.clear()


def pulse(t, start, apex, end):
    """Ease to a single accent and release without a velocity jump."""
    return ease((t-start)/(apex-start))*ease((end-t)/(end-apex))


def arm(p, side, shape, w, t, req, target=None, delivery=0, origin=None, measured=None):
    r = p.rig
    s = 1 if side=="L" else -1
    roles = [k+"."+side for k in ("upper_arm","forearm","hand")]
    shoulder = p.point(roles[0])
    length = sum((r.point(b)-r.point(a)).length for a,b in zip(roles,roles[1:]))
    idle = r.vec(s*.16,.055,-.955)
    if r.obj.get("hm_scan_source")=="HSR0040-Body-037":
        idle+=r.left*s*.027
    x,y,z = ARM_GOALS.get(shape,(.16,.055,-.955))
    if shape=="palm_up":
        x,y,z = PALM_PATH["lateral"],PALM_PATH["forward"],PALM_PATH["height"]
    span=0
    if shape in ("cross","chin","head"):
        opposite="upper_arm."+("L" if side=="R" else "R")
        if opposite in r.names:
            span=clamp(((r.point(roles[0])-r.point(opposite)).length/length-.6985)/.1586,0.,1.)
    if shape=="chin":
        x,y,z=-.17-.022*span,.295+.04*span,.04
        if req.get("motion")=="think" and gesture_support.available(r,req):
            y+=.052
            z-=.018
        if r.obj.get("hm_scan_source"):
            y+=.03
            z+=.01
        if req.get("motion")=="laugh":
            # A hand rising toward the mouth instead of reaching past the waist.
            x-=.028
            y+=.092+.068*pulse(t,.425,.575,.735)+.041*pulse(t,.71,.825,.98)
            z+=.062
    if shape=="head":
        x,y,z=-.028-.082*span,.228,.355
        if req.get("motion")=="confused":
            z+=.020*pulse(t,.62,.73,.85)
    if shape=="surprise":
        x,y,z=.32,.49,(-.14 if side==req["side"] else -.29)
    if shape=="cross":
        x=-(s*(shoulder-p.point("chest")).dot(r.left)/length+.13)
        depth=.389+.102*span if side=="R" else .416+.174*span
        if r.obj.get("hm_scan_source"):depth+=.04 if side=="R" else .016
        y=depth-(shoulder-p.point("chest")).dot(r.front)/length
        z=-.54
        if side=="L" and gesture_support.available(r,req):
            width=(r.point("upper_arm.L")-r.point("upper_arm.R")).length/r.height
            clearance=clamp((.244-width)/.028,0,1)
            y+=.048*clearance
            z-=.02*clearance
        if side=="L" and r.obj.get("hm_scan_source"):z+=.035
        if side=="R":
            z += .31
    intent = r.vec(s*x,y,z)
    if target is not None and shape=="point":
        intent = unit(target-shoulder)*.90
    goal = (shoulder if origin is None else origin) + idle.lerp(intent,w)*length
    if shape=="cross":
        goal+=r.left*s*length*.19*pulse(t,.03,.22,.43)
        goal+=r.front*(.33 if side=="R" else .37)*length*math.sin(math.pi*clamp(w,0,1))
        if side=="R":
            # Clear the other sleeve while it is still rising, then draw in.
            phase=clamp((t-.20)/.52,0,1)
            goal+=(r.front*.18+r.up*.065)*length*math.sin(math.pi*phase)**2
    if shape=="belly":
        goal+=r.front*length*.14*math.sin(math.pi*clamp(w,0,1))
    if shape=="palm_up":
        goal += r.front*length*PALM_PATH["advance_arc"]*math.sin(math.pi*clamp(w,0,1))
        # Start carrying the wrist towards the recipient before lifting it.
        # Flexing the elbow against an almost vertical upper arm otherwise
        # drives the elbow backwards at the beginning of the offer.
        u=clamp(w,0,1)
        goal += r.front*length*.41*u*(1-u)**3
    if shape in ("head","chin","face"):
        # The forearm travels outside the chest on its way up to the face.
        arc = math.sin(math.pi*clamp(w,0,1))
        goal += r.vec(s*.15,.31,0)*length*arc
        if req.get("motion")=="laugh" and shape=="chin" and r.obj.get("white_figure") and r.obj.get("hm_bundled_actor"):
            goal+=r.left*s*length*.038*pulse(t,.04,.20,.40)
    if delivery and shape in ("palm_up","palm_down","point","reach","open","spread"):
        goal += performance.arm_arc(r,side,w,delivery,shape)*length
    if target is not None and shape not in ("point","grip"):
        goal = goal.lerp(target,min(1,w))
    pole = r.vec(s*.37,-.36,-.90)
    if shape=="palm_up":
        out = PALM_PATH["pole_start"]+(PALM_PATH["pole_out"]-PALM_PATH["pole_start"])*ease(w)
        pole = r.vec(s*out,-.36,-.90)
    if shape in ("head","face","chin","cross"):
        pole = r.vec(s*.67,-.1,-.82)
    if shape=="head":pole=pole.lerp(r.vec(s*.15,.62,-.84),ease((w-.39)/.53))
    if shape=="chin":pole=pole.lerp(r.vec(s*.28,.60,-.9),ease((w-.39)/.53))
    if shape=="cross":
        pole=r.vec(s*.94,.32 if side=="L" and r.obj.get("hm_scan_source") else .12,-.88)
    if shape=="belly":pole=pole.lerp(r.vec(s*.70,-.09,-.86),ease(w))
    if req.get("motion")=="turn":
        # Keep the swing plane in the turning trunk's frame.
        heading=p.delta("hips")
        goal=shoulder+heading @ (goal-shoulder)
        pole=heading @ pole
    if shape in ("palm_up","point","shrug"):
        key = "palm_pole_degrees" if shape!="point" else "point_pole_degrees"
        pole = rotate(unit(goal-shoulder),s*POLICY[key]*min(1,w)) @ pole
    if measured is not None:
        wrist,elbow=measured
        goal=shoulder+wrist*length
        pole=elbow
        if target is not None:
            goal=goal.lerp(target,min(1,w))
        if delivery and shape=="palm_up":
            goal+=performance.arm_arc(r,side,w,delivery,shape)*length*.55
    if req.get("recipient")=="diagonal" and shape in ("palm_up","reach","point") and target is None:
        goal+=r.left*(s*.115*length*clamp(w,0,1))
    solve_limb(p,roles,goal,pole,r.front)
    if measured is not None:
        # A nearly straight arm leaves its axial rotation indeterminate. Use the
        # registered cloth's anterior direction at rest, then share the turning
        # of an active offer with the shoulder as flexion makes the plane stable.
        a,b,c=roles
        upper=p.point(b)-p.point(a)
        lower=p.point(c)-p.point(b)
        rest_upper=r.point(b)-r.point(a)
        rest_lower=r.point(c)-r.point(b)
        guided=alignment(rest_upper,r.front,upper,r.front)
        p.set_delta(a,guided.slerp(p.delta(a),.25*clamp(w,0,1) if shape=="palm_up" else 0))
        parent=p.parent_delta(b)
        p.set_delta(b,(parent @ rest_lower).rotation_difference(lower) @ parent)
    extras = {}
    reliable = all(k+"."+side in r.names for k in ("index1","pinky1","middle1","index3"))
    if reliable and shape:
        current = p.delta(roles[2])
        rest_long,rest_norm,_ = r.palm_axes(side)
        hand_direction = None
        palm = None
        if shape in ("palm_up","shrug"): palm = r.up
        elif shape=="palm_down": palm = -r.up
        elif shape=="point":
            hand_direction = unit(target-p.point(roles[2])) if target is not None else unit(r.front+r.left*(s*.28 if req.get("recipient") else 0))
            palm = -r.up
        elif shape=="cross": palm,hand_direction = -r.front,r.left*(-s)
        elif shape=="head":
            fore=unit(p.point(roles[2])-p.point(roles[1]))
            palm,hand_direction = unit(project(-s*r.left,fore)),fore
        elif shape=="chin":
            fore=unit(p.point(roles[2])-p.point(roles[1]))
            palm,hand_direction=unit(project(-s*r.left-r.front*.45,fore)),fore
        elif shape=="belly": palm = r.left*(-s)
        elif shape=="grip" and target is not None:
            palm,hand_direction = -s*r.left,r.front
        if req.get("palm_world"): palm = unit(r.obj.matrix_world.to_3x3().inverted() @ Vector(req["palm_world"]))
        if req.get("direction_world"): hand_direction = unit(r.obj.matrix_world.to_3x3().inverted() @ Vector(req["direction_world"]))
        if palm is not None or hand_direction is not None:
            if hand_direction is None and palm is not None:
                fore = unit(p.point(roles[2])-p.point(roles[1]))
                projected = project(fore,unit(palm))
                hand_direction = unit(projected) if projected.length>.08 else r.front
            org = p.q.copy()
            orient_hand(p,side,palm,hand_direction,shape=="point")
            blend = min(1,w)
            if delivery < 0 and shape in ("palm_up","palm_down","point","reach","open","spread"):
                delay = .065 if shape=="palm_up" else .15
                blend -= delay*abs(delivery)*math.sin(math.pi*blend)**2
            if shape=="palm_up" and blend>.88:
                blend=1-(1-blend)*ease((.995-blend)/(.995-.88))
            for name in (r.names[roles[1]],r.names[roles[2]]):
                p.q[name] = org.get(name,IDENTITY).slerp(p.q[name],blend)
            p.cache.clear()
            if w>=.98:
                if palm is not None: extras["palm"] = list(unit(r.obj.matrix_world.to_3x3() @ palm))
                if hand_direction is not None and shape=="point": extras["finger"] = list(unit(r.obj.matrix_world.to_3x3() @ hand_direction))
        uncurl=min(1,w)
        if shape=="palm_up" and getattr(req.get("_phrase"),"planted",False):
            uncurl+=.11*math.sin(math.pi*uncurl)**2
        hand_shape="cover" if shape=="chin" and req.get("motion")=="laugh" else shape
        curls=None
        if shape=="grip" and req.get("_mannequin_cup"):
            hand_shape="open"
            gather=pulse(w,.12,.5,.77)*.145
            curls={d:.18-.155*uncurl+gain*gather for d,gain in
                   (("index",.7),("middle",.85),("ring",1.),("pinky",1.1))}
        fitted=(r.obj.get("hm_bundled_actor") and r.obj.get("white_figure") and
                not r.obj.get("hm_fit_skin") and r.obj.get("hm_actor") in ("male","female"))
        if fitted and hand_shape in ("pinch","fist") and req.get("motion") in ("fist","pinch"):
            # A softer performance reduces the arm accent. It still needs to
            # complete the explicitly requested contact between the fingers.
            gain=req["intensity"]*(.85+.15*req["style"])*{"calm":.9,"tense":1.05}.get(req["emotion"],1.)
            if 0<gain<1.:uncurl=clamp(w/gain,0,1)
        if fitted and req.get("motion") in ("fist","angry","pinch","hold","point","think") and not req.get("overlay"):
            gain=.45 if req["motion"]=="hold" else 1.
            extras["_knuckle"]=gain*ease((uncurl-.03)/.28)
        if fitted and hand_shape=="fist":
            close_fist(p,side,uncurl,t,r.obj["hm_actor"])
            if uncurl>=.999:extras["fist"]=True
        elif fitted and hand_shape=="pinch":
            close_pinch(p,side,uncurl,t,r.obj["hm_actor"])
        else:
            fingers(p,side,hand_shape,uncurl,t,curls=curls)
        if shape=="palm_up" and req.get("_phrase") and r.obj.get("hm_actor")=="female":
            # Open the thumb progressively on the narrower Rocketbox hand.
            # Keep the recipient-facing palm and wrist path unchanged.
            long,normal,radial=r.palm_axes(side)
            role="thumb1."+side
            opening=ease((w-.12)/.75)
            axis=p.parent_delta(role) @ unit(long.cross(radial+normal*.45))
            p.set_delta(role,rotate(axis,14*opening)@p.delta(role))
        if shape=="pinch":
            if not fitted:pinch_tips(p,side,min(1,w))
            if uncurl>=.98: extras["pinch"] = True
        if shape=="grip" and target is not None:
            rest_long,rest_normal,_ = r.palm_axes(side)
            center = cup_pad(r,side,req["motion"]=="pick")
            radius = req.get("_radius",.023*r.height)
            approach=math.sin(math.pi*clamp(w,0,1))
            reach=clamp(((r.point("middle1."+side)-r.point(roles[2])).length/r.height-.0584)/.0097,0,1)
            outward=(r.left*s*.105-r.front*(.016+.048*reach))*r.height*approach
            desired = target-p.delta(roles[2]) @ (center+rest_normal*radius)+outward
            hand_delta = p.delta(roles[2])
            wrist=p.point(roles[2]).lerp(desired,min(1,w))
            if req.get("_mannequin_cup"):wrist=approach_cup(shoulder,wrist,length)
            solve_limb(p,roles,wrist,pole,r.front)
            p.set_delta(roles[2],hand_delta)
            if req["motion"]=="pick":
                # Let the palm follow the approach angle while keeping its normal on the cup.
                # Alternate orientation and pad placement as the elbow flexes under the load.
                for _ in range(2):
                    fore = unit(p.point(roles[2])-p.point(roles[1]))
                    along = unit(unit(project(fore,palm)).lerp(unit(r.front-r.up*.215),ease((w-.67)/.29)))
                    normal = p.delta(roles[2]) @ rest_normal
                    orient_hand(p,side,normal.lerp(palm,min(1,w)),along)
                    hand_delta=p.delta(roles[2]).copy()
                    desired=target-hand_delta @ (center+rest_normal*radius)+outward
                    wrist=p.point(roles[2]).lerp(desired,min(1,w))
                    if req.get("_mannequin_cup"):wrist=approach_cup(shoulder,wrist,length)
                    solve_limb(p,roles,wrist,pole,r.front)
                    p.set_delta(roles[2],hand_delta)
            if req.get("_mannequin_cup"):
                close_on_cup(p,side,radius,center,w)
            else:
                enclose(p,side,radius,ease((w-.54)/.32),1-ease((w-.91)/.09),center,
                        req["motion"]=="hold" and gesture_support.available(r,req))
            if req.get("_cup_hold"):
                # The little finger is shorter and meets the tapered lower wall.
                gain=ease((w-.76)/.23)
                for digit,extra in (("ring",3.5),("pinky",10.5 if r.obj["hm_actor"]=="female" else 4.)):
                    for joint,mult in ((2,1.),(3,.6)):
                        key=f"{digit}{joint}.{side}"
                        hinge=p.parent_delta(key)@finger_axis(r,digit,joint,side)
                        p.set_delta(key,rotate(hinge,gain*extra*mult)@p.delta(key))
            if w>=.999 and req.get("object"): extras["grasp_object"] = req["object"]
    elif reliable:
        fingers(p,side,"",0,t)
    captured_offer=reliable and shape=="palm_up" and measured is not None
    if reliable and req.get("palm_world") and (captured_offer or not req.get("elbow_offset_deg")) and shape in ("reach","palm_up","palm_down","open","point"):
        share_palm_twist(p,side,req["style"])
    if captured_offer:
        phrase=req.get("_phrase")
        if phrase:
            from elbow import rotate_arm_plane
            from phrasing import ramp
            shoulder=p.point(roles[0]).copy()
            axis=unit(p.point(roles[2])-shoulder)
            start=p.point(roles[1])-shoulder
            if not req.get("_measure_swivel"):
                # Start sharing palm rotation before the forearm reaches its limit.
                rotate_arm_plane(p,side,axis,phrase.swivel*ramp((phrase.u-.26)/.56))
        share_captured_forearm_twist(p,side,req["style"])
        if phrase and req.get("_measure_swivel"):
            phrase.swivel=signed_angle(start,p.point(roles[1])-shoulder,axis)
    if shape and req.get("elbow_offset_deg"):
        from elbow import offset_elbow
        offset_elbow(p, side, req["elbow_offset_deg"] * ease(clamp(w,0,1)))
    return extras


def relax_ankle(p,s):
    """Let the free toe drop while the knee folds instead of locking it horizontally."""
    from audit import hinge_angle
    r=p.rig
    foot="foot."+s
    if "toe."+s not in r.names:return
    d=r.point("toe."+s)-r.point(foot)
    flexion=hinge_angle(r,p,foot,d,r.up)
    lo,hi=ANATOMY["screening"]["ankle"]
    desired=clamp(flexion,lo+1,hi-1)
    if abs(desired-flexion)<1e-5:return
    parent=p.parent_delta(foot)
    change=rotate(d.cross(r.up),desired-flexion)
    p.set_delta(foot,parent @ change @ parent.inverted() @ p.delta(foot))


def turn_step(t,leading,intervals=None):
    """Use the same swing interval for the ankle path and the support mask."""
    if not intervals:return clamp(t*2.2-(.03 if leading else 1.05),0,1)
    # Two successive support masks must share an integer sample. Leave
    # a double-support interval of at least one display step at the transfer.
    middle=1.04/2.2
    half=max(.01/2.2,.501/max(2,intervals))
    a,b=(.095,middle-half) if leading else (middle+half,.955)
    return clamp((t-a)/(b-a),0,1)


def foot_lock(p,side,ankle,foot_rotation=None,preserve_bend=False,knee_out=.05):
    r = p.rig
    roles = [k+"."+side for k in ("thigh","shin","foot")]
    if preserve_bend and (ankle-p.point(roles[2])).length < 1e-6: return
    pole = r.front + r.left*(knee_out if side=="L" else -knee_out)
    if preserve_bend:
        original = p.point(roles[1])-p.point(roles[0])
        plane = project(original,unit(ankle-p.point(roles[0])))
        if plane.length>.015*r.height:
            pole = plane
        # Start with the current upper/lower leg frame. A millimetre of foot correction
        # must not rebuild a different axial orientation at a nearly straight knee.
        hip=p.point(roles[0]); line=ankle-hip; axis=unit(line)
        u,v=[(r.point(b)-r.point(a)).length for a,b in zip(roles,roles[1:])]
        span=clamp(line.length,abs(u-v)+1e-5,u+v-1e-5)
        along=(u*u-v*v+span*span)/(2*span)
        perpendicular=unit(project(pole,axis))
        new_knee=hip+axis*along+perpendicular*math.sqrt(max(0,u*u-along*along))
        p.set_delta(roles[0],unit(original).rotation_difference(unit(new_knee-hip)) @ p.delta(roles[0]))
        knee=p.point(roles[1])
        current=unit(p.point(roles[2])-knee)
        p.set_delta(roles[1],current.rotation_difference(unit(hip+axis*span-knee)) @ p.delta(roles[1]))
    else:
        solve_limb(p,roles,ankle,pole,-r.front)
    p.set_delta(roles[2],foot_rotation if foot_rotation is not None else IDENTITY)


def synthesize(r, req, t, target=None):
    motion = req["motion"]
    spec = LIBRARY[motion]
    dressed_idle=(motion=="stand" and r.obj.get("hm_bundled_actor") and r.obj.get("hm_actor")=="female"
                  and req.get("movement_reference","auto")=="auto")
    if dressed_idle:
        # The recorded idle starts in a wide step on this rig. Use its planted
        # two-foot stance and the existing breathing and relaxed-hand controller.
        spec = LIBRARY["breathe"]
    # Shoe mesh on the bundled Rocketbox rig sits 4.58 mm below the ankle-based floor.
    sole_lift=.00285 if dressed_idle else 0.
    side = req["side"]
    s = 1 if side=="L" else -1
    delivery = performance.amount(req)
    u = t/max(.12,1-req["hold"]-.16)
    settle = ease(performance.phase(u,delivery) if delivery else u)
    if motion=="palm_up":
        settle=performance.offer_progress(t,req["hold"],delivery)
    w = settle*req["intensity"]*(.85+.15*req["style"])
    if req["emotion"]=="calm": w *= .9
    if req["emotion"]=="tense": w *= 1.05
    arm_weight=w
    if motion=="pick" and target is not None:
        arm_weight=ease(performance.phase(t/.48,delivery) if delivery else t/.48)*req["intensity"]
        w=ease(t/.45)*(1-ease((t-.55)/.41))*req["intensity"]
        settle=w
    data = spec.get("body",{})
    p = perform_clip(r,spec["clip"],t) if "clip" in spec else Pose(r)
    recorded = (measured_motion.record(req,t,delivery)
                if motion in ("stand","palm_up","walk") and measured_motion.enabled(r,req) else None)
    supported = standing.available(r,req)
    phrase = req.get("_phrase")
    stance = supported and req.get("_stance",True)
    path = supported and req.get("_path",True)
    if motion=="stand" and recorded is not None:
        p=Pose(r)
        p.offset_hips(r.up*r.height*(-.005+.0014*math.sin(t*math.tau)))
    if "clip" in spec and req["intensity"]!=1 and not (motion=="stand" and recorded is not None):
        neutral = retarget(r,spec["clip"],0)
        gain = req["intensity"]
        for name,q in p.q.items():
            base = neutral.q.get(name,IDENTITY)
            change = base.inverted() @ q
            if change.w<0: change.negate()
            axis,rad = change.to_axis_angle()
            p.q[name] = base @ Quaternion(axis,rad*gain)
        hip = r.names["hips"]
        p.loc[hip] = neutral.loc[hip]+(p.loc[hip]-neutral.loc[hip])*gain
        p.cache.clear()
    if "clip" not in spec:
        wave = math.sin(t*math.tau)
        breath = math.sin(t*math.tau*(1 if motion=="stand" else 1.25))*(.0015+.0025*data.get("breath",0))
        lateral = s*data.get("shift",0)*w
        drop = data.get("drop",0)*w
        forward = -.84*drop
        if motion=="squat":forward=-.783*drop
        if motion=="palm_up":
            lateral += s*.003*settle
            forward += .009*settle
        # Different lead times for pelvis, shoulders and head. These are
        # animation beats, not physiological limits.
        gain=req["intensity"]*(.85+.15*req["style"])
        nod=0.
        tilt=data.get("tilt",0)*w
        yaw=data.get("head_yaw",0)*settle
        if motion=="gaze":yaw=-yaw
        shrug=data.get("shrug",0)*w
        bounce=0.
        accent=0.
        if motion=="nod":
            accent=pulse(t,.14,.395,.735)*gain
            nod=data["nod"]*(pulse(t,.165,.37,.675)-.13*pulse(t,.57,.73,.95))*gain
        elif motion=="confused":
            yaw=(14*pulse(t,.045,.26,.55)-12*pulse(t,.38,.63,.97))*gain
            tilt*=1-ease((t-.20)/.37)
        elif motion=="surprise":
            accent=pulse(t,.08,.315,.72)*gain
            shrug=data["shrug"]*(.2*w+accent)
            forward-=.009*accent
            nod=-7*pulse(t,.055,.27,.58)*gain
        elif motion=="laugh":
            def chuckle(t):
                return gain*(pulse(t,.085,.285,.46)+.80*pulse(t,.425,.575,.735)+.52*pulse(t,.71,.825,.98))
            accent=chuckle(t)
            bounce=data["bounce"]*chuckle(t-.04)
            shrug=6*chuckle(t+.055)
            nod=data["nod"]*chuckle(t-.026)-5*pulse(t,.02,.155,.29)*gain
        if req.get("_fit_step"):
            rotate_body=rotate(r.up,-s*data.get("yaw",0)*w)
            # Load the support leg before the other foot leaves the floor.
            first=pulse(t,0.,.154,.476)
            second=pulse(t,.399,.663,1.)
            weight=-s*0.026*first
            move=(rotate_body @ r.left)*(s*0.026*second)
            lateral=lateral*ease((t-.75)/.25)+weight+move.dot(r.left)
            forward+=move.dot(r.front)
            drop+=.004*(first+second)
        p.offset_hips(r.vec(lateral,forward,-.007+sole_lift-drop+breath-bounce)*r.height)
        p.joint("hips",r.up,-s*data.get("yaw",0)*w)
        lean = data.get("lean",0)*w + (5 if req["emotion"]=="sad" else 0)*settle
        if motion=="nod":lean+=4*accent
        if motion=="surprise":lean+=data["lean"]*(accent-.72*w)
        if motion=="laugh":lean+=data["lean"]*(1.30*accent-.60*w)
        if motion=="squat":lean+=21*w
        for role,scale in (("spine",.45),("chest",.55)):
            if role in r.names: p.joint(role,r.left,lean*scale+breath*90)
        if spec.get("hand")=="palm_up" and "chest" in r.names:
            p.set_delta("chest",rotate(r.up,-s*.40*PALM_PATH["clavicle"]*ease(settle)) @ p.delta("chest"))
        if "head" in r.names:
            head = rotate(r.up,-s*yaw) @ rotate(r.front,s*tilt) @ rotate(r.left,nod)
            p.set_delta("head",p.parent_delta("head") @ head)
        for k in SIDES:
            if "clavicle."+k in r.names:
                p.joint("clavicle."+k,r.front,(1 if k=="L" else -1)*shrug)
                if (k==side or spec.get("bilateral")) and spec.get("hand") in ("point","reach","cross","head"):
                    clav = "clavicle."+k
                    p.set_delta(clav,rotate(r.up,(-1 if k=="L" else 1)*16*w) @ p.delta(clav))
                elif k==side and spec.get("hand")=="palm_up":
                    clav = "clavicle."+k
                    p.set_delta(clav,rotate(r.up,-s*PALM_PATH["clavicle"]*ease(settle)) @ p.delta(clav))
    elif spec["clip"] in ("Idle_Loop","Walk_Loop","Jog_Fwd_Loop","Sitting_Enter","Sitting_Exit","Idle_Talking_Loop"):
        from repair import bounded_wrist
        if "spine" in r.names and "chest" in r.names:
            # Share excessive local chest motion between lumbar and thoracic segments.
            chest = p.delta("chest").copy()
            spine = p.delta("spine").copy()
            relative = p.parent_delta("chest").inverted() @ chest
            if relative.w<0: relative.negate()
            if relative.angle>math.radians(38):
                rotation = IDENTITY.slerp(relative,min(.5,1-math.radians(38)/relative.angle))
                p.set_delta("spine",spine @ rotation)
                p.set_delta("chest",chest)
        for k in SIDES:
            if all(d+"1."+k in r.names for d in DIGITS):
                fingers(p,k,"",0,t)
                bounded_wrist(p,k,1.0)
    if recorded is not None:
        measured_motion.carriage(p,req,recorded)
    relaxed=measured_motion.uses_relaxed_stance(r,req)
    response=gesture_support.available(r,req)
    if response:
        stance_feet=gesture_support.apply(p,req,t,delivery)
    elif relaxed and (motion=="stand" or ("clip" not in spec and motion not in ("turn","squat","pick"))):
        measured_motion.relax_stance(p)
    if stance:
        upright=phrase.torso if phrase else standing.upright
        p,stance_feet=upright(r,req,t,w,delivery)
    if stance or "clip" not in spec or (recorded is not None and motion=="stand"):
        for k in SIDES:
            goal=r.point("foot."+k)+r.up*(sole_lift*r.height)
            yaw=IDENTITY
            if recorded is not None and motion in ("stand","palm_up"):
                stagger=(.014 if relaxed else .029) if motion=="stand" else .018
                goal=goal+r.front*(1 if k==side else -1)*stagger*r.height
            elif motion=="turn":
                step=turn_step(t,k==side,req.get("_fit_step"))
                yaw=rotate(r.up,-s*data.get("yaw",0)*ease(step)*req["intensity"])
                swing=math.sin(step*math.pi)
                lift=.037*r.height*swing
                if req.get("_fit_step"):
                    # Lift from the actual sole. Zero vertical velocity at both
                    # ends prevents a snap when floor support takes over.
                    lift=r.sole_lift+.00028*r.height+lift*swing
                    if r.obj.get("hm_actor")=="female":
                        goal+=r.left*(1 if k=="L" else -1)*r.height*(.009+.015*swing**2)
                goal=r.point("hips")+yaw @ (goal-r.point("hips"))+r.up*lift
            foot_lock(p,k,stance_feet[k] if stance or response else goal,yaw)
    overlay = req.get("overlay")
    armspec = LIBRARY[overlay] if overlay else spec
    origins = {}
    if delivery:
        if armspec.get("hand"):
            origins = {k:p.point("upper_arm."+k).copy() for k in SIDES}
        if motion in ("walk","run"):
            feet = [(k,p.point("foot."+k).copy(),p.delta("foot."+k).copy()) for k in SIDES]
            # Running contains flight and a more extended stance leg than walking.
            pelvis_gain = .55 if motion == "run" else 1
            p.offset_hips(p.point("hips")-r.point("hips")+performance.gait_offset(p,delivery)*pelvis_gain)
            for k,ankle,orientation in feet:
                foot_lock(p,k,ankle,orientation,preserve_bend=True)
        if not (stance and (motion=="palm_up" or phrase)):
            performance.carriage(p,req,settle if motion=="palm_up" else clamp(u,0,1),delivery)
    targets = {}
    for k in SIDES:
        do_arm = k==side or armspec.get("bilateral",False)
        mode = armspec.get("hand","") if do_arm else ""
        if motion=="squat" and not overlay:mode="balance"
        measured=None
        if recorded is not None and (not mode or mode=="palm_up") and not overlay:
            measured=measured_motion.arm_points(r,req,k,recorded,delivery,w)
            if motion=="walk":
                measured_motion.swing(p,k,measured,delivery)
        if do_arm and motion=="pick" and target is not None and not overlay: mode="grip"
        if path and not overlay:
            arm_path=phrase.arm if phrase else standing.arm_targets
            measured=arm_path(r,req,k,w,t,delivery)
        if stance or path or "clip" not in spec or mode or (motion=="stand" and measured is not None):
            amount=arm_weight
            if motion=="surprise" and mode=="surprise":
                delay=0 if k==side else .05
                amount=gain*(.63*ease((t-.115-delay)/.35)+.37*pulse(t,.115+delay,.43+delay,.90))
            if mode in ("point","reach","cross","spread","shrug","chin","belly"):
                first,last={"point":(.06,.53),"reach":(.09,.68),"cross":((.09 if k=="R" else .035),(.63 if k=="R" else .69)),
                            "spread":(.03,.61),"shrug":(.13,.52),"chin":(.10,.73),"belly":(.025,.51)}[mode]
                if motion=="laugh" and mode=="chin":first,last=.025,.44
                phase=clamp((t-first)/(last-first),0,1)
                amount=ease(performance.phase(phase,delivery) if delivery else phase)*req["intensity"]*(.85+.15*req["style"])
                amount*={"calm":.9,"tense":1.05}.get(req["emotion"],1.)
            targets[k] = arm(p,k,mode,amount if mode else 0,t,req if mode or motion=="turn" else {},target if do_arm else None,
                             delivery if mode else 0,origins.get(k) if mode else None,measured)
            if mode=="cross" and all(b+"."+k in r.names for b in ("index1","middle1","pinky1")):
                from repair import bounded_wrist
                bounded_wrist(p,k,req["style"])
        if not mode and motion in ("walk","sit","rise") and r.obj.get("hm_scan_source")=="HSR0040-Body-037":
            role="upper_arm."+k
            clearance=3.
            if motion=="rise":clearance+=2.+3.5*pulse(t,.42,.63,.87)
            p.set_delta(role,rotate(r.front,(1 if k=="L" else -1)*clearance) @ p.delta(role))
    if req["emotion"] in ("sad","happy","tense") and "head" in r.names:
        p.set_delta("head",rotate(r.left,{"sad":10,"happy":-5,"tense":4}[req["emotion"]]*settle) @ p.delta("head"))
    return p,targets
