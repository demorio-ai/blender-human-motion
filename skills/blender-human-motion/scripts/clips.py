"""Body-frame retargeting of bundled, sampled CC0 animation clips."""
import gzip
import json
import math
from functools import lru_cache
from mathutils import Quaternion
from intent import HOME
from rig import basis, DIGITS, SIDES, clamp, rotate, unit, Pose


def frames_of_reference(r, anatomical_head=True):
    links = {"hips":"spine","spine":"chest","chest":"neck","neck":"head"}
    for side in ("L","R"):
        for chain in (("clavicle","upper_arm","forearm","hand","middle1"),("thigh","shin","foot","toe"),
                      *((d+"1",d+"2",d+"3") for d in DIGITS)):
            for a,b in zip(chain,chain[1:]):
                links[a+"."+side] = b+"."+side
    out = {}
    for role,name in r.names.items():
        child = links.get(role)
        direction = r.point(child)-r.point(role) if child in r.names else r.obj.data.bones[name].tail_local-r.point(role)
        if role=="head" and anatomical_head and unit(direction).dot(r.up)<.80:
            # A terminal Biped head points out of the face. The upright source
            # frame describes a skull, not the direction of its controller tail.
            direction = r.up
        if role in ("hips","spine","chest","neck","head"):
            secondary = r.front
        elif role.startswith(("hand.","thumb","index","middle","ring","pinky")) and all(
                key+"."+role[-1] in r.names for key in ("middle1","pinky1","index1","hand")):
            secondary = r.palm_axes(role[-1])[1]
        else:
            secondary = r.front
        if abs(unit(direction).dot(secondary))>.93:
            secondary = r.up if abs(unit(direction).dot(r.up))<.93 else r.left
        out[role] = basis(direction,secondary)
    return out


@lru_cache(maxsize=8)
def load(name):
    with gzip.open(HOME/"motions"/(name+".json.gz"),"rt",encoding="utf8") as file:
        return json.load(file)


def retarget(r, name, t):
    return retarget_data(r,load(name),t)


def perform_clip(r,name,t):
    p=retarget(r,name,t)
    if name not in ("Jog_Fwd_Loop","Walk_Loop"): return p
    data=load(name)
    # A repeating stride on a flat surface must finish at its starting elevation.
    vertical=data["samples"][-1][0][2]-data["samples"][0][0][2]
    p.offset_hips(p.point("hips")-r.point("hips")-r.up*(vertical*r.height*t))
    if name!="Jog_Fwd_Loop": return p
    # A periodic five-sample binomial filter on the leg channels preserves the clip
    # duration and forward displacement across the fast swing-to-stance transition.
    step=1/(len(data["samples"])-1)
    neighbors=[retarget(r,name,(t+step*k)%1) for k in (-2,-1,0,1,2)]
    for s in SIDES:
        for family in ("thigh","shin","foot","toe"):
            role=family+"."+s
            if role not in r.names: continue
            n=r.names[role]
            q=neighbors[0].q[n].copy()
            total=1
            for frame,w in zip(neighbors[1:],(4,6,4,1)):
                total+=w
                q=q.slerp(frame.q[n],w/total)
            p.q[n]=q
        p.cache.clear()
        # Leave room for weight-bearing hip extension on this fast authoring clip.
        role="thigh."+s
        child="shin."+s
        rest=r.point(child)-r.point(role)
        rel=p.parent_delta(role).inverted() @ p.delta(role)
        bend=unit(r.front-unit(rest)*r.front.dot(unit(rest)))
        moved=rel @ unit(rest)
        hip_angle=math.degrees(math.atan2(moved.dot(bend),moved.dot(unit(rest))))
        if hip_angle < -29:
            p.set_delta(role,p.parent_delta(role) @ rotate(rest.cross(bend),-29-hip_angle) @ rel)
    return p


def contact_plan(r,name):
    """Find low, slow toe intervals on the unpinned performance in source time."""
    data=load(name)
    count=len(data["samples"])
    poses=[perform_clip(r,name,i/(count-1)) for i in range(count)]
    plan=[]
    levels=[]
    for i,p in enumerate(poses):
        planted=[]
        for side in SIDES:
            role="toe."+side if "toe."+side in r.names else "foot."+side
            here=p.point(role)
            # The walking toe is still raised during heel strike. Pin it only
            # after it lowers to the floor, letting the foot roll onto the sole.
            toe_window=.02 if name=="Walk_Loop" else .06
            lower=(here-r.point(role)).dot(r.up)<toe_window*r.height
            lo,hi=max(0,i-1),min(count-1,i+1)
            travel=poses[hi].point(role)-poses[lo].point(role)
            planar=(travel-r.up*travel.dot(r.up)).length/(hi-lo)
            # Metres per authoring frame normalized by the target actor's height.
            if lower and planar<.024*r.height: planted.append(side)
        plan.append(planted)
        heights=[]
        for side in planted:
            role="toe."+side if "toe."+side in r.names else "foot."+side
            heights.append((p.point(role)-r.point(role)).dot(r.up))
        levels.append(-sum(heights)/len(heights) if heights else None)
    if name not in ("Walk_Loop","Jog_Fwd_Loop") or all(z is None for z in levels):
        return plan,[0.]*count
    # Keep the runner's weight over the planted leg. In flight, interpolate only the
    # offset between supports, retaining the recorded rise and fall of the pelvis.
    known=[i for i,z in enumerate(levels[:-1]) if z is not None]
    if not known: return plan,[0.]*count
    period=count-1
    for i in range(period):
        if levels[i] is not None: continue
        left=max((j for j in known if j<i),default=known[-1]-period)
        right=min((j for j in known if j>i),default=known[0]+period)
        mix=(i-left)/(right-left)
        levels[i]=levels[left%period]*(1-mix)+levels[right%period]*mix
    levels[-1]=levels[0]
    return plan,levels


def retarget_data(r, clip, t, anatomical_head=True):
    if not hasattr(r,"clip_frames"):
        r.clip_frames = {}
    if anatomical_head not in r.clip_frames:
        r.clip_frames[anatomical_head] = frames_of_reference(r,anatomical_head)
    axes = r.clip_frames[anatomical_head]
    body = basis(r.left,r.up)
    rows = clip["samples"]
    index = t*(len(rows)-1)
    a, b = rows[int(index)],rows[min(len(rows)-1,int(index)+1)]
    mix = index-int(index)
    pos = [x+(y-x)*mix for x,y in zip(a[0],b[0])]
    p = Pose(r)
    p.offset_hips(r.vec(*pos)*r.height)
    ordered = sorted(enumerate(clip["roles"],1),key=lambda pair:
                     len(r.obj.data.bones[r.names[pair[1]]].parent_recursive) if pair[1] in r.names else 999)
    for i,role in ordered:
        if role in r.names:
            q = Quaternion(a[i]).slerp(Quaternion(b[i]),mix)
            p.set_delta(role,body @ q @ axes[role].inverted())
    return p
