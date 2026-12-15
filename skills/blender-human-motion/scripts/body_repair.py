"""Bounded support correction. Only the common ground-plane displacement is editable."""
import math
import bpy
from mathutils import Vector
from animation import action_meta,curves
from audit import inspect,sample_metadata
from body_motion import translation_bone,check_controls
from repair import StrainCheck,outcomes
from rig import SIDES


def translation_plan(r,bone,original,slot,profile,meta,options):
    scene=bpy.context.scene
    first,last=scene.frame_start,scene.frame_end
    if (set(options)-{"frames","floor_z","body_fit","sample_hz","half_frames",
                     "check_sole_patches","character_limits","require_leg_reference","body_type","require_character_limits"} or
            any(set(x)-{"contacts","dynamic"} for x in options.get("frames",{}).values()) or
            any(meta.get(k) for k in ("scene_props","contact_plan","offer_holds","box_grasps")) or
            any(set(x)-{"contacts","dynamic","phase","motion","event"} for x in meta.get("frames",{}).values())):
        raise ValueError("物体や保護指定のある動作は全体を移動できません")
    if not isinstance(meta.get("body_fit",{}),dict):raise ValueError("保存済みの接地情報が不正です")
    if "floor_z" not in options and "floor_z" not in meta.get("body_fit",{}):
        raise ValueError("水平な固定床の高さを指定してください")
    if not profile["ready"] or last<=first:
        raise ValueError("体格計測と複数時点の接地が必要です")
    path=bone.path_from_id("location")
    targets=[c for c in curves(original,slot) if c.data_path==path]
    if (len(targets)!=3 or {c.array_index for c in targets}!={0,1,2} or
            any(c.lock or c.mute or c.modifiers or not c.keyframe_points for c in targets)):
        raise ValueError("移動元のXYZのキーが不足またはロックされています")
    keys=[tuple(float(k.co.x) for k in c.keyframe_points) for c in targets]
    times=keys[0]
    if (len(times)<2 or any(k!=times for k in keys) or times[0]!=first or times[-1]!=last or
            max(b-a for a,b in zip(times,times[1:]))>1.00001 or
            any(k.interpolation not in ("BEZIER","LINEAR") for c in targets for k in c.keyframe_points)):
        raise ValueError("全区間の時刻が一致した移動キーが必要です")
    anchors={}
    shifts=[]
    max_shift=.08*min(x["leg_m"] for x in profile["sides"].values())
    unit=scene.unit_settings.scale_length
    for t in times:
        scene.frame_set(int(math.floor(t)),subframe=t-math.floor(t))
        ob=r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        authored=sample_metadata(meta.get("frames",{}),options.get("frames",{}),t)
        support=authored.get("contacts",[])
        if not support or not set(support)<=set(SIDES):
            raise ValueError("全時点で接地する足の指定が必要です。推定だけでは変更しません")
        offsets=[]
        entering={}
        for side in SIDES:
            if side not in support:
                anchors.pop(side,None)
                continue
            name=r.names.get("toe."+side) or r.names["foot."+side]
            pos=ob.matrix_world@ob.pose.bones[name].head
            if side in anchors:offsets.append(anchors[side]-pos)
            else:entering[side]=pos.copy()
        if not offsets:
            if shifts:raise ValueError("足の支持が連続せず左右の共通移動を確認できません")
            offsets=[Vector((0.,0.,0.))]
        if (offsets[0]-offsets[-1]).xy.length*unit>.001:
            raise ValueError("左右で異なる滑りがあり共通移動での補正はできません")
        delta=sum(offsets,Vector((0,0,0)))/len(offsets)
        delta.z=0
        # A new plant is observed on a frame which can itself already have
        # drifted. Transfer the correction of the continuing support, then
        # independently test both feet on every shared sample that follows.
        for side,pos in entering.items():anchors[side]=pos+delta
        if delta.length*unit>max_shift:
            raise ValueError("脚長に対する移動量が大きく接地意図の確認が必要です")
        # The carrier may itself be rotated. Its translation is expressed
        # in the parent-transformed bind axes, never the posed child axes.
        pb=ob.pose.bones[bone.name]
        transform=pb.bone.matrix_local
        if pb.parent:
            transform=pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @ transform
        shifts.append((ob.matrix_world @ transform).to_3x3().inverted() @ delta)
    if shifts[-1].length*profile["m_per_local_up"]>.001:
        raise ValueError("終点を保存できないため原作を維持")
    shifts[-1].zero()
    return path,times,shifts


def apply_shifts(action,slot,path,times,shifts):
    for c in curves(action,slot):
        if c.data_path!=path:continue
        j=c.array_index
        for i,k in enumerate(c.keyframe_points):
            l=max(0,i-1)
            h=min(len(shifts)-1,i+1)
            slope=(shifts[h][j]-shifts[l][j])/(times[h]-times[l])
            dx=shifts[i][j]
            left,right=k.handle_left.copy(),k.handle_right.copy()
            left.y+=dx+(left.x-times[i])*slope
            right.y+=dx+(right.x-times[i])*slope
            k.co.y+=dx
            if k.interpolation=="BEZIER":
                k.handle_left_type=k.handle_right_type="FREE"
                k.handle_left=left
                k.handle_right=right
        c.update()


def correct_support(r,options,style,record_source=None):
    scene=bpy.context.scene
    saved=(scene.frame_current,scene.frame_subframe)
    ad=r.obj.animation_data
    if not ad or not ad.action:raise ValueError("既存の動作を選んでください")
    original=ad.action
    slot=ad.action_slot
    slot_id=slot.identifier if slot else None
    times=[]
    edges=StrainCheck()
    def run(callback):
        return inspect(r,constraints=options,style=style,meshes=True,comparison_times=times,
                       strain_check=callback)
    before=run(edges.remember)
    if record_source:record_source(before)
    result=dict(original_action=original.name,original_slot=slot_id,active_action=original.name,
                candidate_action=None,accepted=False,status="retained_original",changed_bones=[],
                before=before,after=before,comparison=outcomes(before,before))
    def select(action):
        ad.action=action
        if slot_id:ad.action_slot=next(s for s in action.slots if s.identifier==slot_id)
    try:
        if before["coverage"]["missing"]:
            result.update(status="unverified",reason="必須測定に不足があります")
            return result
        if not any(i["code"]=="foot_slide" and i.get("contact_source")=="explicit" for i in before["issues"]):
            result.update(status="retained_original" if before["issues"] else "already_clear",
                          reason="指定した支持足の滑りがないため変更なし")
            return result
        try:
            check_controls(r,["hips"])
            bone=translation_bone(r)
            path,grid,shifts=translation_plan(r,bone,original,slot,before["body_profile"],action_meta(r),options)
        except ValueError as err:
            result["reason"]=str(err)
            return result
        candidate=original.copy()
        candidate.name=original.name+" · Floor"
        original.use_fake_user=candidate.use_fake_user=True
        candidate["hm_original_action"]=original.name
        if slot_id:candidate["hm_original_slot"]=slot_id
        select(candidate)
        import character,json
        data=action_meta(r)
        fit=data.setdefault("body_fit",{})
        character.store(fit,character.resolve(fit,options),before["body_profile"])
        candidate["hm_metadata"]=json.dumps(data,separators=(",",":"))
        apply_shifts(candidate,ad.action_slot,path,grid,shifts)
        after=edges.check(run)
        compare=outcomes(before,after)
        compare["mesh_edges"]=after["edge_comparison"]
        baseline={(i["frame"],i["code"],i["role"],i["component"]):i["value"] for i in before["issues"]}
        more=sum(i["value"]>baseline.get((i["frame"],i["code"],i["role"],i["component"]),0)+1.e-4
                 for i in after["issues"])
        compare["worsened"]=more
        improved=(before["metrics"]["foot_slide"]["max"]*.8 >= after["metrics"]["foot_slide"]["max"]
                  and after["metrics"]["foot_slide"]["flagged"]<before["metrics"]["foot_slide"]["flagged"])
        safe=(before["metrics"].get("sole_patch",{}).get("max") is not None
              and after["metrics"].get("sole_patch",{}).get("max") is not None
              and not (more or compare["introduced"] or compare["lost_coverage"] or compare["intent_regressions"]
               or edges.new or edges.worse or after["coverage"]["missing"])
              and after["coverage"]["sample_count"]==before["coverage"]["sample_count"]
              and all(after["metrics"][k]["observations"]>=before["metrics"][k]["observations"]
                      for k in ("foot_slide","chain_stretch","fit_surface","sole_depth","sole_gap"))
              and after["metrics"]["sole_patch"]["max"]<=before["metrics"]["sole_patch"]["max"]+.1)
        result.update(candidate_action=candidate.name,after=after,comparison=compare)
        if safe and improved:
            result.update(accepted=True,active_action=candidate.name,status="improved",changed_bones=[bone.name])
        else:result["reason"]="接地の改善と副作用の検査を両方通過できず元の動作を維持"
        return result
    finally:
        if not result["accepted"] and ad.action!=original:select(original)
        scene.frame_set(saved[0],subframe=saved[1])
