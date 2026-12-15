"""Save the playback window and unkeyed FK pose along with the previous Action."""
import bpy
import json
from action_guard import action_signature

KEY="hm_source_state"


def rest_snapshot(r):
    # Numeric tolerance absorbs Blender's float round trip when re-opening a copy.
    return {b.name:[b.parent.name if b.parent else None,
                    [*b.head,*b.tail,*(v for row in b.matrix for v in row)]]
            for b in r.obj.data.bones}


def same_rest(saved,current):
    import math
    return (saved.keys()==current.keys() and all(
        parent==current[k][0] and len(values)==len(current[k][1])
        and all(math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-6)
                for a,b in zip(values,current[k][1]))
        for k,(parent,values) in saved.items()))


def capture(r):
    scene=bpy.context.scene
    ad=r.obj.animation_data
    # Action reassignment alone does not restore unkeyed channels (or a static pose).
    poses={}
    for bone in r.obj.pose.bones:
        mode=bone.rotation_mode
        rotation=(bone.rotation_quaternion if mode=="QUATERNION" else
                  bone.rotation_axis_angle if mode=="AXIS_ANGLE" else bone.rotation_euler)
        poses[bone.name]=[mode,list(rotation),list(bone.location),list(bone.scale)]
    return dict(action=ad.action.name if ad and ad.action else None,
                source_signature=action_signature(ad.action,ad.action_slot) if ad and ad.action else None,
                slot=ad.action_slot.identifier if ad and ad.action_slot else None,
                frames=[scene.frame_start,scene.frame_end],current=scene.frame_current,
                subframe=scene.frame_subframe,pose=poses,rest=rest_snapshot(r),fit_skin=r.obj.get("hm_fit_skin"),
                leg_profile=r.obj.get("hm_leg_profile"))


def remember(action,state):
    if action and state and action.name!=state["action"]:
        action[KEY]=json.dumps(state,separators=(",",":"),allow_nan=False)


def restore_profile(r,state):
    if state and "leg_profile" in state:
        from legs import for_rig,stored_profile
        prior=state["leg_profile"]
        if prior is None:
            if "hm_leg_profile" in r.obj:del r.obj["hm_leg_profile"]
        else:
            for_rig(json.loads(prior),r)
            r.obj["hm_leg_profile"]=prior
        r.leg_profile=stored_profile(r.obj)


def restore(r):
    from facial import restore_face
    from surface import activate_surface,reference_modifiers
    ad=r.obj.animation_data
    current=ad.action if ad else None
    state=json.loads(current[KEY]) if current and KEY in current else None
    def previous(key):
        # A marker left on the object belongs to an earlier correction.
        # It may only confirm that the original is already the active Action.
        if current and current.get("hm_original_action"):
            return current.get(key)
        if current and current.name==r.obj.get("hm_original_action"):
            return r.obj.get(key)
        return None
    name=state["action"] if state else previous("hm_original_action")
    slot_id=state["slot"] if state else previous("hm_original_slot")
    static=state is not None and name is None
    if not ad or (not static and (not name or name not in bpy.data.actions)):
        raise ValueError("復元する元Actionが見つかりません")
    if not static and sum(a.name==name for a in bpy.data.actions)!=1:
        raise ValueError("同名の元Actionがあります。元のファイルから再検査してください")
    destination=None if static else bpy.data.actions[name]
    if state:
        if "rest" in state and not same_rest(state["rest"],rest_snapshot(r)):
            raise ValueError("復元先の骨格が変わっています。元のファイルで骨の追加・長さ・向き・親子関係を確認してください")
        if any(k not in r.obj.pose.bones or r.obj.pose.bones[k].rotation_mode!=row[0]
               for k,row in state["pose"].items()):
            raise ValueError("復元先のボーンまたは回転形式が変更されています")
        if not static and previous("hm_original_action")!=name:
            raise ValueError("保存した動作と復元先のActionが一致しません")
    slot=None
    if slot_id and destination:
        slot=next((s for s in destination.slots if s.identifier==slot_id),None)
        if slot is None:raise ValueError("復元先のActionスロットがありません")
    if state and state.get("source_signature") and state["source_signature"]!=action_signature(destination,slot):
        raise ValueError("復元先の元Actionのキーが変更されています。元のファイルから再検査してください")
    if state and state.get("leg_profile") is not None:
        from legs import for_rig
        for_rig(json.loads(state["leg_profile"]),r)
    restore_face(r,current,destination)
    ad.action=destination
    if slot:ad.action_slot=slot
    if current!=destination:
        activate_surface(r,destination)
        if current and current.get("hm_original_surface_flags"):
            flags=json.loads(current["hm_original_surface_flags"])
            for modifier in reference_modifiers(r):
                if modifier.name in flags:modifier.show_viewport,modifier.show_render=flags[modifier.name]
    scene=bpy.context.scene
    if state:
        for k,(mode,rotation,location,scale) in state["pose"].items():
            bone=r.obj.pose.bones[k]
            if mode=="QUATERNION":bone.rotation_quaternion=rotation
            elif mode=="AXIS_ANGLE":bone.rotation_axis_angle=rotation
            else:bone.rotation_euler=rotation
            bone.location=location
            bone.scale=scale
        if state["fit_skin"] is None:
            if "hm_fit_skin" in r.obj:del r.obj["hm_fit_skin"]
        else:r.obj["hm_fit_skin"]=state["fit_skin"]
        restore_profile(r,state)
        scene.frame_start,scene.frame_end=state["frames"]
        scene.frame_set(state["current"],subframe=state["subframe"])
    else:scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(restored_action=name,restored_static=static,restored_playback=state is not None,
                frames=[scene.frame_start,scene.frame_end],current=scene.frame_current+scene.frame_subframe)
