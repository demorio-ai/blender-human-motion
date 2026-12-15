"""Optional acting choices in the rig's anatomical frame, before hand and foot constraints."""
import math

from intent import LIBRARY
from rig import SIDES, clamp, rotate


def amount(request):
    weight = request.get("performance_amount", 1.0)
    return {"powerful": weight, "fluid": -weight}.get(request.get("performance"), 0.0)


def phase(t, delivery):
    """Advance or delay the middle of a phrase, keeping its duration and endpoints."""
    u = clamp(t, 0, 1)
    return u + delivery * (.19 if delivery > 0 else .09) * math.sin(math.pi*u)**2


def offer_progress(t, hold, delivery):
    """Reach over the requested moving interval and ease into the palm-up hold."""
    u = clamp(t / (1-hold),0,1)
    u += (.12 if delivery>0 else .055)*delivery*math.sin(math.pi*u)**2
    return u**3 * (10+u*(-15+6*u))


def gait_offset(pose, delivery):
    """Move the pelvis towards the lower foot while keeping the authored ankle targets."""
    r = pose.rig
    feet = pose.point("foot.R") - pose.point("foot.L")
    support = math.tanh(feet.dot(r.up) / (.045*r.height))
    lateral, drop = (.003, .008) if delivery > 0 else (.010, .002)
    return r.vec(lateral*support, 0, -drop) * (r.height*abs(delivery))


def turn(pose, role, axis, degrees):
    if role in pose.rig.names:
        pose.set_delta(role, rotate(axis,degrees) @ pose.delta(role))


def lean_trunk(pose, degrees):
    # Biped can parent both thighs to its first spine bone. Pitch only segments
    # above that fork so a torso accent cannot lift a planted foot.
    r = pose.rig
    segments = [role for role in ("spine", "chest") if role in r.names and
                all(r.obj.data.bones[r.names[role]] not in r.obj.data.bones[r.names["thigh."+s]].parent_recursive
                    for s in SIDES)]
    for role in segments:
        share = .55 if role == "spine" else .45
        turn(pose, role, r.left, degrees * (share if len(segments) == 2 else 1))


def carriage(pose, request, progress, delivery):
    """Layer trunk phrasing and arm carriage onto the source pose before reaching IK."""
    r = pose.rig
    weight = abs(delivery)
    side = 1 if request["side"] == "L" else -1
    motion = request["motion"]
    if motion in ("walk","run"):
        stride = (pose.point("foot.L")-pose.point("foot.R")).dot(r.front)
        stride = math.tanh(stride / (.22*r.height))
        lean, twist, roll = (6.0, 3.0, .8) if delivery > 0 else (1.0, 9.0, 2.8)
        lean_trunk(pose,lean*weight)
        turn(pose,"chest",r.up,twist*stride*weight)
        turn(pose,"chest",r.front,roll*stride*weight)
        for k in SIDES:
            mirror = 1 if k == "L" else -1
            spread = 8.0 if delivery > 0 else 2.5 + 2.0*mirror*stride
            turn(pose,"upper_arm."+k,r.front,mirror*spread*weight)
            turn(pose,"forearm."+k,r.left,(-8.0 if delivery > 0 else -2.0)*weight)
        return
    if motion in ("blink","gaze"):
        return
    # During a unilateral reach a fluid torso leads the hand, then unwinds into the hold.
    arch = math.sin(math.pi*progress)**2
    lean, twist = (3.8*progress + 4*arch, 2.5*arch) if delivery > 0 else (1.1*progress, 9*arch)
    if motion=="palm_up":
        # Carry the shoulder towards the recipient. An oversized early twist
        # used to advance the shoulder and then pull it back past the elbow.
        lean,twist = ((3.8 if delivery>0 else 1.1)*progress+1.0*arch,2.1*arch)
    lean_trunk(pose,lean*weight)
    armspec = LIBRARY[request.get("overlay", motion)]
    if armspec.get("hand") and not armspec.get("bilateral"):
        turn(pose,"chest",r.up,-side*twist*weight)
        clavicle = 1.4 if motion=="palm_up" else (3 if delivery>0 else 8)
        turn(pose,"clavicle."+request["side"],r.up,-side*arch*weight*clavicle)


def arm_arc(r, side, weight, delivery, shape):
    envelope = math.sin(math.pi*clamp(weight,0,1))**2 * abs(delivery)
    # Free-space path in arm lengths. Offset is zero at both the start and the hold.
    lateral, forward, height = (.018, .025, -.055) if delivery > 0 else (.14, -.035, .15)
    if shape=="palm_up":
        lateral,forward,height = (.010,.022,-.032) if delivery>0 else (.025,.035,.075)
    return r.vec(lateral if side=="L" else -lateral,forward,height)*envelope
