"""Stationary performance in character space. Shape parameters are acting choices,
not population ranges. Compute the pelvis from the lengths of both planted legs."""
import math
from rig import Pose, SIDES, rotate, clamp, unit

def blend(t):
    t=clamp(t,0,1)
    return t*t*(3-2*t)

def available(r, req):
    roles=("thigh","shin","foot","upper_arm","forearm","hand")
    return (req["motion"] in ("stand","palm_up") and req.get("movement_reference","auto")=="auto"
            and all(role+"."+s in r.names for role in roles for s in SIDES))

def upright(r, req, t, w, delivery):
    p=Pose(r)
    h=r.height
    active=req["motion"]=="palm_up"
    sign=1 if req["side"]=="L" else -1
    # The support leg remains the same when a phrase on the other side follows.
    progress=clamp(w,0,1) if active else 0.
    lead=progress if req.get("_phrase") else blend(progress*1.34)
    sweep=math.sin(math.pi*lead)**2
    breath=math.sin(math.tau*t)
    pitch=clamp(((r.point("thigh.L")+r.point("thigh.R")-
                  r.point("upper_arm.L")-r.point("upper_arm.R"))*.5).dot(r.front)/h*190,-6,10)
    lumbar=clamp((r.point("spine")-r.point("hips")).dot(r.front)/h*45,0,1) if "spine" in r.names else 0.
    # The calibrated FK rest pose has its own tilt. Keep the spine targets
    # independent while stacking the pelvis above both planted ankles.
    supported=req.get("_upright_support") or getattr(req.get("_phrase"),"planted",False)
    pelvic_cue=4.0 if supported else 14.
    reach_turn=-sign*(6.5*lead+(2.8 if delivery<0 else .8)*sweep)
    # Start from the rest shoulder/hip offset. A shifted biped spine may also
    # parent the legs. Restore those through an absolute two-foot solve below.
    for name,pitch_angle,twist,roll in (
        ("hips", -3.-pelvic_cue*lumbar,-1.+.3*reach_turn,.12*(1-lead)),
        ("spine",pitch*.58,-1.+.62*reach_turn,.1),
        ("chest",pitch*1.16+1.5+10*lumbar+lead*(2.25+delivery)+.27*breath,1.+reach_turn,-.9+sign*.65*lead),
        ("neck",pitch*.5+2.5,1.+sign*8*lead,-.55),
        ("head",3.2+1.75*lead,1.+sign*(14 if req.get("recipient") else 6)*blend(2*progress),-.85),
    ):
        if name in r.names:
            p.set_delta(name,rotate(r.front,roll) @ rotate(r.up,twist) @ rotate(r.left,pitch_angle))
    for s in SIDES:
        d=1 if s=="L" else -1
        role="clavicle."+s
        if role in r.names:
            old=p.delta(role)
            p.set_delta(role,rotate(r.up,-d*(3.+(4.8*lead if s==req["side"] else 0))) @
                        rotate(r.front,-d*(1.3-.30*breath)) @ old)

    # Compute the common vertical offset allowed by the more extended leg.
    lift=getattr(r,"sole_lift",0.)
    goals={s:r.point("foot."+s)+r.vec(0,(-.009 if s=="L" else .009)*h,lift) for s in SIDES}
    hip=(p.point("thigh.L")+p.point("thigh.R"))*.5
    anchor=(goals["L"]+goals["R"])*.5
    diff=hip-anchor
    dx=(.014*(1.-lead)+sign*(.015+.005*delivery)*lead)*h
    dy=(.010+.021*lead+.004*sweep)*h
    planar=r.left*(dx-diff.dot(r.left))+r.front*(dy-diff.dot(r.front))
    dz=[]
    for s in SIDES:
        a,b,c=[name+"."+s for name in ("thigh","shin","foot")]
        u=(r.point(b)-r.point(a)).length
        v=(r.point(c)-r.point(b)).length
        knee=math.radians(5.+2.*lead+.4*breath+max(0,delivery)*sweep*3)
        span2=u*u+v*v+2*u*v*math.cos(knee)
        rel=p.point(a)+planar-goals[s]
        vertical=rel.dot(r.up)
        dz.append(math.sqrt(max(0,span2-(rel-r.up*vertical).length_squared))-vertical)
    p.offset_hips(planar+r.up*min(dz))
    return p,goals

def arm_targets(r,req,side,w,t,delivery):
    """Create an arm triangle from a shallow upper-arm sweep and delayed forearm lift."""
    d=1 if side=="L" else -1
    a,b,c=[name+"."+side for name in ("upper_arm","forearm","hand")]
    u=(r.point(b)-r.point(a)).length
    v=(r.point(c)-r.point(b)).length
    idle=0.5-0.5*math.cos(t*math.tau)
    active=req["motion"]=="palm_up" and side==req["side"]
    k=clamp(w,0.,1.) if active else 0.
    swing=math.sin(k*math.pi)
    forward=-4.+1.8*d+.38*idle+34.*k+4.*swing
    lower=9.+2.6*d+.65*idle+((88.-2.6*d)-9.)*k+delivery*(-8.)*swing
    elbow_width=8.6+5.2*k+1.75*swing
    wrist_width=1.2-(11.0 if not req.get("recipient") else 2.4)*k
    # Clearance at the waist is a property of the dressed scan. Let the
    # forearm open at rest, losing the offset as the hand leaves the body.
    if req.get("_phrase"):
        # Clear the thigh before closing the forearm towards the recipient.
        from phrasing import ramp
        wrist_width+=(8.5 if r.obj.get("hm_actor")=="female" else 6.)*(1-ramp((k-.02)/.81))
    elif r.obj.get("hm_scan_source")=="HSR0040-Body-037":
        wrist_width+=(6.5 if side=="L" else 7.)*(1-blend(3*k))
    if req["motion"]=="palm_up" and not active:
        forward-=3.*clamp(w,0,1)
        lower-=4.*clamp(w,0,1)
    def direction(deg,width):
        theta=math.radians(deg)
        return unit(r.vec(d*math.tan(math.radians(width)),math.sin(theta),-math.cos(theta)))
    elbow=direction(forward,elbow_width)*(u/(u+v))
    wrist=elbow+direction(lower,wrist_width)*(v/(u+v))
    return wrist,elbow
