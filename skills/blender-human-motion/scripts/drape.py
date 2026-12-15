"""Fit a newly generated relaxed stance to a selected skin. Never re-pose an input Action."""
import bpy
import contact
from rig import SIDES,rotate
from controls import ease

def offset(p,side,amount):
    if not amount:return
    r=p.rig
    arm="upper_arm."+side
    wrist="hand."+side
    keep=p.delta(wrist).copy()
    p.set_delta(arm,rotate(r.front,amount*(1 if side=="L" else -1)) @ p.delta(arm))
    p.set_delta(wrist,keep)

def fit(r,meta):
    """Calibrate in a copy of the generated FK pose, before fitting surface offsets."""
    import animation
    from surface import reference_skin
    if (not r.obj.get("hm_fit_skin") or r.obj.get("hm_bundled_actor") or
        any(item["motion"] not in ("stand","palm_up") or
            any(k in item for k in ("target_world","object","overlay","elbow_offset_deg"))
            for item in meta["sequence"])):return
    skin=reference_skin(r)
    if skin is None:return
    pool=contact.measurements(r,[skin])[skin.name]
    scene=bpy.context.scene
    first,last=scene.frame_start,scene.frame_end
    scene.frame_set(first)
    def read():
        return animation.evaluated_pose(r,r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    initial=read()
    bones=["upper_arm."+s for s in SIDES]+["hand."+s for s in SIDES]
    if any(r.obj.pose.bones[r.names[k]].rotation_mode!="QUATERNION" for k in bones):
        return {"status":"non_quaternion"}
    bases={k:r.obj.pose.bones[r.names[k]].rotation_quaternion.copy() for k in bones}
    def write(values):
        for k,q in values.items():r.obj.pose.bones[r.names[k]].rotation_quaternion=q
        bpy.context.view_layer.update()
    angles={}
    trials=[]
    try:
        for deg in range(7):
            if deg:
                for s in SIDES:offset(initial,s,1.)
                write({k:initial.q[r.names[k]] for k in bones})
            ob=skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if len(ob.data.vertices)!=len(skin.data.vertices):return {"status":"topology_changed"}
            parts={}
            contact.add_surfaces(parts,pool,ob.matrix_world,contact.coords(ob.data))
            if not all(k in parts for k in ("torso","forearm.L","forearm.R","hand.L","hand.R")):
                return {"status":"missing_regions"}
            intersections={s:sum(contact.count_pairs(parts,a+"."+s,"torso") for a in ("forearm","hand")) for s in SIDES}
            trials.append(intersections)
            for s in SIDES:
                if not intersections[s] and s not in angles:angles[s]=deg
            if len(angles)==2:break
    finally:write(bases)
    meta_result={"initial_triangle_pairs_by_degree":trials,"offset_degrees":angles}
    if len(angles)<2:return dict(meta_result,status="no_clearance")
    if not any(angles.values()):return dict(meta_result,status="already_clear")
    # Keep a one-degree allowance for movement only when a real crossing was found.
    # Return to the original performance as soon as the wrist is in front of the waist.
    for s in SIDES:
        if angles[s]:angles[s]=min(6,angles[s]+1)
    prev={}
    for f in range(first,last+1):
        scene.frame_set(f)
        p=read()
        for s in SIDES:
            if not angles[s]:continue
            shoulder="upper_arm."+s
            wrist="hand."+s
            advance=(p.point(wrist)-p.point(shoulder)).dot(r.front)/r.height
            offset(p,s,angles[s]*(1-ease((advance-.055)/.15)))
            for role in (shoulder,wrist):
                name=r.names[role]
                animation.write_rotation(r.obj.pose.bones[name],p.q[name],f,prev)
    scene.frame_set(first)
    return dict(meta_result,status="applied")
