"""Stress-test the edit boundaries and angular speed peaks of keyed FK channels."""
import math
import numpy as np
from animation import curves

def samples(ob,original,slot_id,changed,first,last,fps):
    """Refine both sides of a landmark by 16x. Keep the independent 120 Hz gate."""
    if first>=last or not changed:return []
    paths={ob.pose.bones[name].path_from_id("rotation_quaternion") for name in changed
           if ob.pose.bones[name].rotation_mode=="QUATERNION"}
    if not paths:return []
    def tracks(act):
        slot=next((s for s in act.slots if s.identifier==slot_id),None)
        out={}
        for c in curves(act,slot):
            if c.data_path in paths:out.setdefault(c.data_path,{})[c.array_index]=c
        return out
    a,b=tracks(original),tracks(ob.animation_data.action)
    div=math.ceil(120/fps)
    if (last-first)*div>400000:raise ValueError("検査区間を分割してください")
    grid=np.arange(first*div,last*div+1)/div
    def quats(fc):
        q=np.array([[fc[j].evaluate(x) for j in range(4)] for x in grid],dtype=np.float64)
        return q/np.maximum(1e-12,np.linalg.norm(q,axis=1)[:,None])
    def delta(q1,q2):
        return np.degrees(2*np.arccos(np.minimum(1.,abs((q1*q2).sum(axis=1)))))
    focus=set()
    for path in paths:
        if any(set(ch.get(path,()))!=set(range(4)) for ch in (a,b)):continue
        src,dst=quats(a[path]),quats(b[path])
        difference=delta(src,dst)
        changes=np.flatnonzero(difference>1e-4)
        if not len(changes):continue
        focus.update((int(changes[0]),int(changes[-1]),int(np.argmax(difference))))
        focus.update(map(int,np.flatnonzero(np.diff(difference>1e-4))))
        for q in (src,dst):focus.add(int(np.argmax(delta(q[1:],q[:-1])))+1)
    return sorted({first+x/(div*16) for i in focus
                   for x in range(max(0,i*16-16),min((len(grid)-1)*16,i*16+16)+1)})

def preserve_smooth_keys(original,candidate,slot_id,paths,first,last):
    """A linear bake of a smooth curve can introduce velocity jumps at every key."""
    if first>original.frame_range[0] or last<original.frame_range[1]:return []
    def matching(act):
        slot=next((s for s in act.slots if s.identifier==slot_id),None)
        return {(c.data_path,c.array_index):c for c in curves(act,slot)
                if c.data_path in paths and c.data_path.endswith(".rotation_quaternion")}
    src,dst=matching(original),matching(candidate)
    kept=[]
    for path in sorted({p for p,i in src}):
        group=[(path,index) for index in range(4)]
        if any(key not in src or key not in dst or src[key].modifiers or len(src[key].keyframe_points)<2 for key in group):continue
        if not all(k.interpolation=="BEZIER" and k.handle_left_type==k.handle_right_type=="AUTO_CLAMPED"
                   for key in group for k in src[key].keyframe_points):continue
        for key in group:
            curve=dst[key]
            for k in curve.keyframe_points:
                k.interpolation="BEZIER"
                k.handle_left_type=k.handle_right_type="AUTO_CLAMPED"
            curve.update()
        kept.append(path)
    return kept
