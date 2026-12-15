"""Offline, body-relative CMU landmarks for standing, offering a palm and walking."""
import json
import math
from mathutils import Vector
from intent import HOME
from rig import clamp, rotate

DATA=json.loads((HOME/"motions/measured-gestures.json").read_text("utf8"))
# HSR0040-Body-037 registration landmarks in the same frame and arm-length units.
REST={"elbow.L":(.126,-.0153,-.4911),"wrist.L":(.1583,.1347,-.9594),
      "elbow.R":(-.1212,-.049,-.4825),"wrist.R":(-.2853,-.1505,-.9439)}
OFFER_ELBOW_CLEARANCE=.11  # Arm-length units in the elbow guide as the hand approaches its recipient.


def enabled(r,req):
    mode=req.get("movement_reference","auto")
    return mode=="captured" or (mode=="auto" and bool(r.obj.get("hm_scan_source")))


def uses_relaxed_stance(r,req):
    return (r.obj.get("hm_scan_source")=="HSR0040-Body-037" and req.get("movement_reference")!="library"
            and all(k in r.names for k in ("hips","spine","chest","neck","head","clavicle.L","clavicle.R")))


def relax_stance(p):
    """Lower the ribs and settle the shoulder girdle in the registered actor's upright poses."""
    r=p.rig
    # Cumulative corrections in each original segment's frame. The neck and head
    # keep their own inclination instead of inheriting all of the thoracic flexion.
    pitches=(("hips",-12),("spine",1),("chest",13.5),("neck",2),("head",3))
    original={role:p.delta(role).copy() for role,_ in pitches}
    p.offset_hips(p.point("hips")-r.point("hips")+r.vec(0,-.016,.0033)*r.height)
    for role,pitch in pitches:
        p.set_delta(role,original[role] @ rotate(r.left,pitch))
    for side,sign in (("L",1),("R",-1)):
        clavicle="clavicle."+side
        p.set_delta(clavicle,rotate(r.front,-4*sign) @ rotate(r.up,-6*sign) @ p.delta(clavicle))


def sample(motion,t):
    data=DATA[motion]["channels"]
    n=len(data["wrist.R"])
    at=clamp(t,0,1)*(n-1)
    i=min(int(at),n-2)
    t=at-i
    return {k:Vector(a[i]).lerp(Vector(a[i+1]),t) for k,a in data.items()}


def record(req,t,delivery):
    if req["motion"]=="walk":
        # Both cycles begin at left-foot contact and end on its next contact.
        return sample("walk",t)
    u=0 if req["motion"]=="stand" else clamp(t/(1-req["hold"]),0,1)
    u+=delivery*(.105 if delivery>0 else .065)*math.sin(math.pi*u)**2
    # Ease into and out of the selected recording window before holding the offer.
    return sample("offer",u*u*(3-2*u))


def arm_points(r,req,k,rec,delivery,w):
    motion=req["motion"]
    side=req["side"] if motion=="palm_up" else "R"
    reflect=1 if side=="R" else -1
    captured=k if reflect==1 else ("L" if k=="R" else "R")
    s=1 if k=="L" else -1
    def point(key):
        raw=rec[key+"."+captured].copy()
        if motion=="stand":
            raw=Vector(REST[key+"."+captured])
            other="R" if captured=="L" else "L"
            opposite=REST[key+"."+other][1]
            if key=="elbow":
                # A clothed section marks the sleeve centre. Keep the elbow
                # behind the wrist chord so this resting pose flexes at the hinge.
                raw.y=min(raw.y,.50*REST["wrist."+captured][1]-.07)
                opposite=min(opposite,.50*REST["wrist."+other][1]-.07)
            if uses_relaxed_stance(r,req):
                # The source had one hand further behind the pelvis. Retain a
                # smaller asymmetry when standing empty-handed.
                raw.y+=.23*(opposite-raw.y)
        elif motion=="palm_up":
            neutral=Vector(DATA["offer"]["channels"][key+"."+captured][0])
            raw=neutral.lerp(raw,req["intensity"])
            reserve=.38*(1-clamp(w,0,1)) if k==side else .64
            raw=raw.lerp(Vector(REST[key+"."+captured]),reserve)
        raw.x*=reflect
        if key=="elbow":
            # Leave room for a clothed torso when transferring a handshake to an open-palm offer.
            raw.x = s*max(.065,s*raw.x)
        elif motion=="palm_up" and k==side:
            raw.x += s*.17*clamp(w,0,1)
            raw.y += .045*clamp(w,0,1)
        return r.vec(*raw)
    wrist,elbow=point("wrist"),point("elbow")
    if motion=="palm_up" and k==side:
        u=clamp(w,0,1)
        elbow+=r.left*s*OFFER_ELBOW_CLEARANCE*(u*u*(3-2*u))
    return wrist,elbow


def carriage(p,req,rec):
    r=p.rig
    mirror=-1 if req["motion"]=="palm_up" and req["side"]=="L" else 1
    yaw,roll=rec["shoulder_angles"]
    hip_yaw,hip_roll=rec["pelvis_angles"]
    if req["motion"]=="stand" and uses_relaxed_stance(r,req):
        yaw,roll=.35*yaw,.35*roll
        hip_yaw,hip_roll=.35*hip_yaw,.35*hip_roll
    if req["motion"]!="walk":
        dx,dy,dz=rec["hips"]
        p.offset_hips(p.point("hips")-r.point("hips")+r.vec(
            mirror*(.006+.29*dx), .20*dy, -.002+.20*dz)*r.height)
        p.set_delta("hips",rotate(r.up,mirror*.72*hip_yaw) @ rotate(r.front,mirror*.55*hip_roll) @ p.delta("hips"))
    if "chest" in r.names:
        yaw_gain=.40 if req["motion"]=="walk" else .69
        p.set_delta("chest",rotate(r.up,mirror*yaw_gain*(yaw-hip_yaw)) @
                    rotate(r.front,mirror*.52*(roll-hip_roll)) @ p.delta("chest"))
    if "head" in r.names and req["motion"]!="walk":
        p.set_delta("head",rotate(r.up,-mirror*.53*yaw) @ p.delta("head"))


def swing(p,k,points,delivery):
    """Aim upper arm and forearm separately, retaining the existing axial roll and local fingers."""
    r=p.rig
    wrist,elbow=points
    gain=.85-.10*abs(delivery)
    for role,end,aim in (("upper_arm","forearm",elbow),("forearm","hand",wrist-elbow)):
        a,b=role+"."+k,end+"."+k
        old=(p.point(b)-p.point(a)).normalized()
        direction=old.lerp(aim.normalized(),gain).normalized()
        p.set_delta(a,old.rotation_difference(direction) @ p.delta(a))
