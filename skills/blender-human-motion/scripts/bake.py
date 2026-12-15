"""Bake evaluated constraints to an independent FK character inside the output scene."""
import bpy
from animation import evaluated_pose, linearize, write_rotation
from rig import Rig


def fk_copy(r):
    r.require()
    scene = bpy.context.scene
    src = r.obj
    meshes = [o for o in scene.objects if o.type=="MESH" and o.find_armature()==src]
    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = src.name+" · FK"
    dup.parent = None
    dup.animation_data_clear()
    for c in list(dup.constraints): dup.constraints.remove(c)
    scene.collection.objects.link(dup)
    for pb in dup.pose.bones:
        for c in list(pb.constraints): pb.constraints.remove(c)
        pb.rotation_mode = "QUATERNION"
    for ob in meshes:
        new = ob.copy()
        new.data = ob.data.copy()
        scene.collection.objects.link(new)
        if new.parent==src: new.parent = dup
        for mod in new.modifiers:
            if mod.type=="ARMATURE" and mod.object==src: mod.object = dup
    action = bpy.data.actions.new(src.name+" · Evaluated FK")
    dup.animation_data_create().action = action
    action.use_fake_user = True
    if scene.frame_end-scene.frame_start>24000: raise ValueError("FKに変換する区間を短くしてください")
    original_frame = scene.frame_current
    prev = {}
    dup.rotation_mode = "QUATERNION"
    for f in range(scene.frame_start,scene.frame_end+1):
        scene.frame_set(f)
        evaluated = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
        p = evaluated_pose(r,evaluated)
        dup.matrix_world = evaluated.matrix_world
        for prop in ("location","rotation_quaternion","scale"): dup.keyframe_insert(data_path=prop,frame=f)
        for pb in dup.pose.bones:
            source = evaluated.pose.bones[pb.name]
            kwargs = {"parent_matrix":source.parent.matrix,"parent_matrix_local":source.parent.bone.matrix_local} if source.parent else {}
            matrix = source.bone.convert_local_to_pose(source.matrix,source.bone.matrix_local,invert=True,**kwargs)
            loc,_,scale = matrix.decompose()
            pb.location,pb.scale = loc,scale
            write_rotation(pb,p.q[pb.name],f,prev)
            for prop in ("location","scale"): pb.keyframe_insert(data_path=prop,frame=f,group=pb.name)
    linearize(action)
    for ob in [src,*meshes]:
        ob.hide_set(True)
        ob.hide_render = True
    dup["hm_primary"] = True
    dup["hm_source_rig"] = src.name
    scene.frame_set(original_frame)
    return Rig(dup,dict(r.names))
