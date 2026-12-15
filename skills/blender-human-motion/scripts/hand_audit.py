"""Read-only isolated hand workflow. Never infer a body frame from a lone hand."""
import bpy,math
from collections import Counter
import digit_surface
import hand_clearance
import grip_surface
import object_grip
from contact import object_surface,add_surfaces
from contact import coords,measurements
from integrity import timeline
from offer_check import Transit,validate_transits
from finger_opening import Opening,validate
from animation import evaluated_pose
from audit import Audit, FAMILIES, finger_angle, mesh_reference
from rig import DIGITS

def inspect_hand(r,side,style=1.,half_frames=False,*,constraints=None,no_mesh=False):
    scene=bpy.context.scene
    first,last=scene.frame_start,scene.frame_end
    if not 0<=last-first<=24000:raise ValueError("検査するコマ数を確認してください")
    roles=["hand."+side]+[f"{digit}{n}.{side}" for digit in DIGITS for n in range(1,4)]
    missing=sorted({k for k in roles if k not in r.names or k in r.ambiguous})
    if "upper_arm."+side in r.ambiguous:missing.append("upper_arm."+side)
    if missing:raise ValueError("片手検査の対応を --mapping で明示してください: "+", ".join(missing))
    for d in DIGITS:
        bone=r.obj.data.bones[r.names[d+"1."+side]]
        if r.obj.data.bones[r.names["hand."+side]] not in bone.parent_recursive:
            raise ValueError("手首と指の親子関係を確認してください: "+bone.name)
    state=scene.frame_current,scene.frame_subframe
    audit=Audit(r,style)
    rows=[]
    options=constraints or {}
    fps=scene.render.fps/scene.render.fps_base
    metres=scene.unit_settings.scale_length
    skipped=set()
    supported={"half_frames","sample_hz","hand_openings","hand_transits","hand_clearances","box_grasps","object_grips","check_digit_surfaces"}
    skipped.update("片手検査の対象外 "+k for k in options if k not in supported and options[k] is not False and options[k] not in (None,[],{}))
    specs=validate(options.get("hand_openings",[]))
    trips=validate_transits(options.get("hand_transits",[]))
    spaces=hand_clearance.validate(options.get("hand_clearances",[]))
    grip_plan=grip_surface.plan(options.get("box_grasps",[]),{},first,last,skipped)
    tool_plan,_,_=object_grip.plan({},None,options,skipped)
    tools=[object_grip.Grip(q,first,last,skipped) for q in tool_plan]
    tools_by_name={}
    for tool in tools:tools_by_name.setdefault(tool.spec['object'],[]).append(tool)
    if tools and no_mesh:skipped.add('持ち手と道具の表面')
    props=[]
    for name in sorted({q['object'] for q in spaces+grip_plan+tool_plan}):
        prop=scene.objects.get(name)
        if not prop or prop.type!='MESH':raise ValueError("検査対象のメッシュがありません: "+name)
        props.append(prop)
    if any(row["side"]!=side for row in specs+trips+spaces+tool_plan):
        raise ValueError("片手検査は --hand-only と同じ側を指定してください")
    required=Counter()
    surfaces=bool(specs or tools) or options.get("check_digit_surfaces",False)
    meshes=mesh_reference(r) if (surfaces or spaces or grip_plan) and not no_mesh else []
    pools=measurements(r,[obj for obj,*_ in meshes])
    clearances=[hand_clearance.Clearance(q,r,first,last,scene,pools,skipped) for q in spaces]
    grips=[grip_surface.Hold(q,r,first,last,scene,pools,skipped,side) for q in grip_plan]
    openings=[Opening(c,r,pools,first,last,skipped) for c in specs]
    transits=[Transit(c,first,last,skipped) for c in trips]
    if surfaces:
        tags={obj:digit_surface.labels(pools.get(obj.name,{}),n) for obj,n,*_ in meshes}
        raw=digit_surface.raw_reference(tags,metres)
    div=2 if half_frames or options.get("half_frames") or surfaces or spaces or grips else 1
    rate=options.get("sample_hz",0)
    times,div=timeline(first,last,div,fps,max(rate,120 if surfaces or spaces or grips else 0),
                       [r.obj,*props,*[obj for obj,*_ in meshes]])
    try:
        for f in times:
            scene.frame_set(math.floor(f),subframe=f-math.floor(f))
            graph=bpy.context.evaluated_depsgraph_get()
            ob=r.obj.evaluated_get(graph)
            pose=evaluated_pose(r,ob)
            for cue in grips:cue.sample(f,scene,graph,metres*1000,audit,required,skipped)
            for cue in clearances:cue.sample(f,scene,graph,metres*1000,audit,required,skipped)
            for trip in transits:trip.sample(audit,f,pose,ob.matrix_world,metres,fps,required,skipped)
            if surfaces:
                parts={}
                hands={}
                for cue in openings:cue.begin(ob)
                for obj,count,*_ in meshes:
                    ev=obj.evaluated_get(graph)
                    mesh=ev.data
                    if len(mesh.vertices)!=count:
                        skipped.add("メッシュ："+obj.name+" のトポロジー変化")
                        continue
                    xyz=coords(mesh)
                    for cue in openings:cue.collect(obj,xyz,ev.matrix_world,pose,ob.matrix_world,f)
                    if tools:add_surfaces(hands,pools.get(obj.name,{}),ev.matrix_world,xyz)
                    digit_surface.collect(parts,obj,mesh,xyz,ev.matrix_world,tags[obj],raw,skipped)
                for name,grasp in tools_by_name.items():
                    prop=scene.objects[name].evaluated_get(graph)
                    shape=object_surface(prop) if not no_mesh else None
                    if prop.hide_render or prop.hide_viewport or not shape:
                        skipped.add('持ち物が非表示か測定不能 '+name)
                    role='hand.'+side
                    required['prop_surface']+=1
                    if shape and role in hands:
                        hits=sum(p.intersections(shape) for p in hands[role])
                        audit.record('prop_surface',f,role,hits,0,'triangle_pairs',component=name,object=name)
                    for tool in grasp:
                        tool.sample(f,prop,shape,parts,tags,metres*1000,audit,required,skipped)
                for cue in openings:cue.measure(audit,f,metres,required,skipped)
                digit_surface.check(audit,f,parts,required,skipped,raw,sides=(side,))
                digit_surface.check_folds(audit,f,parts,required,skipped,pose,raw,sides=(side,))
            degrees={}
            for d in DIGITS:
                for n in (1,2,3):
                    role=f"{d}{n}.{side}"
                    family=f"thumb{n}" if d=="thumb" else ("mcp","pip","dip")[n-1]
                    try:angle=finger_angle(r,pose,d,n,side)
                    except ValueError:
                        skipped.add(role+" 屈曲軸の同定不可")
                        continue
                    degrees[role]=round(angle,5)
                    bounds=FAMILIES[family]["reference"].get("flexion")
                    if bounds:audit.limits(f,role,"finger_flexion",angle,bounds)
                    else:skipped.add(role+" 判定基準なし")
            # A bone-only rig can still show how far apart the metacarpal
            # heads travel. Do not substitute this chord for a CMC angle.
            span=(ob.matrix_world.to_3x3()@(pose.point("thumb2."+side)-pose.point("index1."+side))).length*metres*1000.
            if not math.isfinite(span) or span<=0.:
                skipped.add("母指と示指の付け根の距離を測定できません")
                span=None
            rows.append({"frame":f,"flexion_delta_deg":degrees,"thumb_index_mcp_mm":span})
    finally:scene.frame_set(state[0],subframe=state[1])
    for cue in tools:
        if cue.data['samples']!=sum(cue.spec['start']<=t<=cue.spec['end'] for t in times):
            skipped.add("物体の保持時点が不足 "+cue.spec['object'])
    for cue in openings:cue.finish(skipped)
    for trip in transits:trip.finish(skipped)
    for key,count in required.items():
        if len(audit.samples[key])<count:skipped.add(key+" の必要な測定が不足")
    details={"thumb_landmarks":{"mcp":["thumb2."+side,"index1."+side],
             "metric":"thumb_index_mcp_mm","scope":"骨の対応点間の実測のみ。母指のCM関節の対立・外転の合否は未判定"}}
    if openings:details["hand_openings"]=[c.data for c in openings]
    if transits:details["hand_transits"]=[t.data for t in transits]
    if clearances:details["hand_clearances"]=[c.data for c in clearances]
    if tools:details["object_grips"]=[c.data for c in tools]
    if grips:details["box_grasps"]=[c.data for c in grips]
    if surfaces or transits or clearances or grips or tools:
        details["metrics"]={k:{"observations":len(audit.samples[k]),"flagged":audit.hits[k],
            "required":v}for k,v in required.items()}
    note=("指定した片手と箱の面を検査。反対側の手、握力、全身と演技の自然さは対象外" if grips else
          "指の屈曲、母指と示指の付け根の距離、指定の片手項目のみ。手首・前腕の回転、物との接触、全身、演技の自然さは対象外")
    if tools:note="指定した片手の保持と物体面の交差を検査。反対側の手、握力、全身と演技の自然さは対象外"
    indices={t:i for i,t in enumerate(times)}
    for row in audit.rows:
        row["sample_index"]=indices.get(row["frame"])
    return {**details,"rig":r.obj.name,"frames":[first,last],"fps":fps,"scope":"isolated_hand","side":side,"frame_count":last-first+1,"readings":rows,
            "issues":audit.rows,"coverage":{"sample_count":len(rows),"step_frames":1/div,"missing":sorted(skipped),
            "status":"incomplete" if skipped else "findings" if audit.rows else "measured"},
            "unknown":[note]+sorted(skipped)}
