"""One-joint alternatives for rejected, unannotated FK takes. No rebaking."""
from collections import defaultdict
import math
import bpy
from mathutils import Quaternion
from animation import action_meta, curves
from audit import hand_angles
from controls import finger_axis
from rig import Pose, rotate, clamp
import take_state

MAX_DEGREES=8.
FADE_SECONDS=.16

def channels(r,role,errors=None):
    def unavailable(reason):
        if errors is not None:errors.append(reason)
    ad=r.obj.animation_data
    pb=r.obj.pose.bones[r.names[role]]
    if pb.rotation_mode!="QUATERNION":return unavailable("回転形式がクォータニオン以外")
    if any(pb.lock_rotation) or (pb.lock_rotations_4d and pb.lock_rotation_w):
        return unavailable("回転をロック中")
    path=pb.path_from_id("rotation_quaternion")
    fs=sorted((f for f in curves(ad.action,ad.action_slot) if f.data_path==path),key=lambda f:f.array_index)
    if [f.array_index for f in fs]!=list(range(4)):return unavailable("回転4成分のキーが不足または重複")
    if any(f.modifiers or f.mute or f.lock or not f.is_valid or (f.group and (f.group.mute or f.group.lock))
           or f.extrapolation!="CONSTANT" for f in fs):return unavailable("カーブのロック・補助処理・無効化・外挿設定")
    grids={tuple(k.co.x for k in f.keyframe_points) for f in fs}
    if len(grids)!=1:return unavailable("回転4成分のキー時刻が不一致")
    if any(k.interpolation!="LINEAR" for f in fs for k in f.keyframe_points):return unavailable("線形補間以外のキー")
    grid=next(iter(grids))
    if len(grid)<2 or len(set(grid))!=len(grid):return unavailable("時刻の重複またはキー不足")
    return fs,grid

def offset(r,role,row,q,style):
    side=role[-1]
    name=r.names[role]
    pose=Pose(r)
    pose.q[name]=q
    if role.startswith("foot."):
        axis=(r.point("toe."+side)-r.point(role)).cross(r.up)
        if axis.length<1e-7:return
        axis=r.rot[name].inverted() @ axis.normalized()
        lo,hi=row["allowed"]
        angle=row["angle_deg"]
        change=clamp(clamp(angle,lo+.5,hi-.5)-angle,-4.,4.)
        delta=q.inverted() @ rotate(axis,change) @ q
    elif role.startswith("hand."):
        from repair import set_wrist_angles
        flex,dev,twist=hand_angles(r,pose,side)
        if row["code"]=="wrist_coupling":
            ratio=math.hypot(flex/(70 if flex>=0 else 60),dev/(20 if dev>=0 else 30))
            scale=min(1.,1.035*style/max(.001,ratio))
            flex,dev=flex*scale,dev*scale
        else:
            lo,hi=row["allowed"]
            if row["component"]=="wrist_twist":twist=clamp(twist,lo+.7,hi-.7)
            elif row["component"]=="wrist_flexion":flex=clamp(flex,lo+.7,hi-.7)
            else:dev=clamp(dev,lo+.7,hi-.7)
        set_wrist_angles(pose,side,flex,dev,twist)
        delta=q.inverted() @ pose.q[name]
    else:
        part=role.split(".")[0]
        axis=finger_axis(r,part[:-1],int(part[-1]),side)
        lo,hi=row["allowed"]
        angle=row["angle_deg"]
        axis=r.rot[name].inverted() @ axis
        delta=q.inverted() @ rotate(axis,clamp(angle,lo+.7,hi-.7)-angle) @ q
    delta.normalize()
    if delta.w<0:delta.negate()
    angle=math.degrees(delta.angle)
    if angle<.02:return
    return Quaternion(delta.axis,math.radians(min(MAX_DEGREES,angle)))

def envelope(t,frames,radius):
    # A max, not a sum. Adjacent peaks cannot double the angular displacement.
    u=min(1.,min(abs(t-f) for f in frames)/radius)
    return 1-u*u*u*(10-15*u+6*u*u)

def sole_heights(report,side):
    return {v["frame"]:v.get("sole."+side,-1.) for v in report["surface_measurements"]}

def foot_guard(before,after,step):
    if not step or step.get("target")!="ankle_flexion":return True
    side=step["role"][-1]
    a,b=sole_heights(before,side),sole_heights(after,side)
    if len(a)!=before["coverage"]["sample_count"] or a.keys()!=b.keys():return False
    # Re-evaluate contact at all dense instants. Never accept movement of
    # an ankle whose sole may be supporting the performer.
    return all(min(a[t],b[t])>.02 or abs(a[t]-b[t])<=1e-6 for t in a)

def windows(rows,component,code):
    """Smallest sufficient excursion first. Never pool opposite error directions."""
    need=math.ceil(len(rows)*.2)
    ordered=sorted(rows,key=lambda x:x["frame"])
    for high in (True,False):
        side=[x for x in ordered if (code=="wrist_coupling" and high) or
              (code!="wrist_coupling" and (x["angle_deg"]>x["allowed"][1])==high)]
        if len(side)<need:continue
        # Try a local interval as well as a mild adjustment along the full excursion.
        width=min(len(side),max(need,math.ceil(len(rows)*.3)))
        mild=sorted(side,key=lambda x:x["value"])[width-1]
        if not component=="ankle_flexion" and (code=="wrist_coupling" or mild["value"]<=8):
            yield mild,side
        if len(side)<=width:continue
        starts=range(0,len(side)-width+1,max(1,width//3))
        for i in sorted(set(starts)|{len(side)-width},
                        key=lambda i:(side[i+width-1]["frame"]-side[i]["frame"],i)):
            sub=side[i:i+width]
            peak=max(sub,key=lambda x:x["value"])
            if code=="wrist_coupling" or peak["value"]<=(4 if component=="ankle_flexion" else 8):
                yield peak,sub
                break

def proposals(r,before,style,small=False,diagnostics=None):
    groups=defaultdict(list)
    for row in before["issues"]:
        role=row["role"]
        if row["code"]!="wrist_coupling" and (row["code"]!="rom" or row["component"] not in (
                "wrist_flexion","wrist_twist","wrist_deviation","finger_flexion","ankle_flexion")):continue
        groups[role,row["code"],row["component"]].append(row)
    plans=[]
    for (role,code,component),rows in groups.items():
        def reject(reason):
            if diagnostics is not None:
                diagnostics.append(dict(role=role,component=component or code,samples=len(rows),
                                        first=min(x["frame"] for x in rows),last=max(x["frame"] for x in rows),
                                        reason=reason))
        if not role.startswith("foot.") and before["coverage"]["hands"].get(role[-1],{}).get("reference")!="pinky1":
            reject("手のひらの基準不足")
            continue
        errors=[]
        data=channels(r,role,errors)
        if not data:
            reject(errors[0])
            continue
        fs,times=data
        radius=max(2.,before["fps"]*FADE_SECONDS)
        if max(b-a for a,b in zip(times,times[1:]))>radius:
            reject("補正幅よりキー間隔が長い")
            continue
        quats=[Quaternion(tuple(f.keyframe_points[i].co.y for f in fs)) for i in range(len(times))]
        if any(not .999<q.magnitude<1.001 for q in quats) or any(a.dot(b)<.1 for a,b in zip(quats,quats[1:])):
            reject("回転の長さまたは連続性が不確か")
            continue
        if component=="ankle_flexion":
            heights=sole_heights(before,role[-1])
            free=[x for x in rows if heights.get(x["frame"],0.)>.03]
            if not free:
                reject("足裏の高さが未測定" if any(heights.get(x["frame"],-1.)==-1. for x in rows)
                       else "指摘時の足裏の高さが基準床から30 mm以下")
                continue
            rows=free
        if small:
            variants=list(windows(rows,component,code))
        else:variants=[(max(rows,key=lambda x:x["value"]),rows)]
        prior=len(plans)
        for peak,interval in variants:
            edits=make_edits(r,before,style,role,code,component,fs,times,radius,quats,peak,interval,small)
            if edits:plans.append(edits)
        if len(plans)==prior:
            reject("隣接区間の接地保護または回転条件で編集不可" if component=="ankle_flexion" else "安全な回転差または編集区間なし")
    if small:return sorted(plans,key=lambda p:(p[0]["degrees"],-p[0]["samples"],p[0]["role"]))[:5]
    return sorted(plans,key=lambda p:(p[0]["target"]=="ankle_flexion",-p[0]["samples"],p[0]["degrees"],p[0]["role"]))[:4]

def make_edits(r,before,style,role,code,component,fs,times,radius,quats,peak,rows,small):
    q=Quaternion(tuple(f.evaluate(peak["frame"]) for f in fs)).normalized()
    delta=offset(r,role,peak,q,style)
    if delta is None:return
    if small:
        degrees=math.degrees(delta.angle)
        if code=="wrist_coupling":degrees*=.8
        elif degrees<MAX_DEGREES-.01 and component!="ankle_flexion":degrees=max(.1,degrees-.53)
        delta=Quaternion(delta.axis,math.radians(degrees))
    # Only the side of the range that motivated this offset.
    frames=[x["frame"] for x in rows if code=="wrist_coupling" or
            (x["angle_deg"]>x["allowed"][1])==(peak["angle_deg"]>peak["allowed"][1])]
    weights=[envelope(t,frames,radius) for t in times]
    # Maintain loop closure, including the two samples straddling the seam.
    if abs(quats[0].dot(quats[-1]))>.99999:
        period=times[-1]-times[0]
        if period<=0:return
        weights=[max(w,envelope(t-period,frames,radius),envelope(t+period,frames,radius))
                 for t,w in zip(times,weights)]
    if component=="ankle_flexion":
        heights=sole_heights(before,role[-1])
        # Don't include even the intervals adjacent to possible stance.
        weights=[w if min((v for f,v in heights.items() if
                  times[max(0,i-1)]<=f<=times[min(len(times)-1,i+1)]),default=0)>.025 else 0.
                 for i,w in enumerate(weights)]
        if abs(quats[0].dot(quats[-1]))>.99999:weights[0]=weights[-1]=min(weights[0],weights[-1])
    edits={}
    for i,(old,w) in enumerate(zip(quats,weights)):
        if w<1e-5:continue
        nq=old @ Quaternion().slerp(delta,w)
        if i and edits.get(i-1,quats[i-1]).dot(nq)<.1:break
        edits[i]=nq
    else:
        if not edits:return
        summary=dict(role=role,target=component or code,samples=len(frames),keys=len(edits),
                     degrees=round(math.degrees(delta.angle),4),fade_seconds=FADE_SECONDS)
        summary["strategy"]="limited" if small else "peak"
        return summary,edits

def switch(ad,act,slot_id):
    ad.action=act
    if slot_id:ad.action_slot=next(s for s in act.slots if s.identifier==slot_id)

def reasons(diff):
    result=[]
    if diff["introduced"]:result.append("新規指摘")
    if diff.get("worsened"):result.append("既存指摘の悪化")
    if diff["lost_coverage"]:result.append("測定範囲の減少")
    if diff["intent_regressions"]:result.append("接触等の後退")
    if diff["new_continuity_findings"]:result.append("回転・加速度の悪化")
    if diff["after_findings"]>=diff["before_findings"]:result.append("指摘数未改善")
    edge=diff.get("mesh_edges") or {}
    if edge.get("new"):result.append("新規の異常辺")
    if edge.get("worsened"):result.append("既存の異常辺の悪化")
    if not diff.get("protected",{}).get("preserved",True):result.append("保護対象の変化")
    if diff.get("sole_preserved") is False:result.append("支持の可能性がある足の変化")
    if diff.get("subframes") and not diff["subframes"]["passed"]:result.append("コマ間の再検査")
    return result

def retry(r,original,state,before,whole,edges,style,constraints,times,dense):
    from audit import inspect
    from repair import outcomes,worsened_findings
    attempts=[]
    log=dict(primary=reasons(whole),attempts=attempts)
    whole["local_search"]=log
    sc=bpy.context.scene
    if before["coverage"]["missing"]:
        log["skip"]="未測定あり"
    elif action_meta(r) or r.obj.get("hm_fit_skin") or set(constraints or {})-{"sample_hz","half_frames","floor_z"}:
        log["skip"]="演技指定・保護・専用スキンあり"
    elif sc.frame_start>original.frame_range[0] or sc.frame_end<original.frame_range[1]:
        a,b=original.frame_range
        log["range"]=dict(action=[a,b],scene=[sc.frame_start,sc.frame_end])
        log["skip"]=f"キー範囲 F{a:.9g}〜{b:.9g} が再生範囲 F{sc.frame_start}〜{sc.frame_end} の外まであります"
    elif sc.frame_end-sc.frame_start>600:
        log["skip"]="局所補正の上限600コマを超える区間"
    if "skip" in log:return
    ad=r.obj.animation_data
    blocked=log["blocked_groups"]=[]
    plans=proposals(r,before,style,diagnostics=blocked)
    if not plans and not blocked:
        log["skip"]="局所補正の対象となる手首・指・足首の指摘なし"
        return
    # Generate the second pass only after all peak edits failed and the
    # active action has been restored. Each attempt starts from the original.
    def candidates():
        seen=set()
        for group in (lambda:plans,lambda:proposals(r,before,style,True)):
            for step,edits in group():
                key=(step["role"],tuple((i,tuple(q)) for i,q in edits.items()))
                if key in seen:continue
                seen.add(key)
                yield step,edits
    for step,edits in candidates():
        role=step["role"]
        trial=original.copy()
        chosen=False
        try:
            trial.name=original.name+" · Local"
            trial.use_fake_user=True
            trial["hm_original_action"]=original.name
            if state["slot"]:trial["hm_original_slot"]=state["slot"]
            take_state.remember(trial,state)
            switch(ad,trial,state["slot"])
            channels4,_=channels(r,role)
            for c in channels4:
                for index,q in edits.items():c.keyframe_points[index].co.y=q[c.array_index]
                c.update()
            after=edges.check(lambda fn:inspect(r,constraints=constraints,style=style,meshes=True,
                                    comparison_times=times,strain_check=fn))
            diff=outcomes(before,after)
            diff["protected"]=whole["protected"]
            diff["mesh_edges"]=after["edge_comparison"]
            diff["worsened"]=[x for x in worsened_findings(before,after) if x["code"]!="mesh_strain"]
            if "inspection_only" in whole:diff["inspection_only"]=whole["inspection_only"]
            failures=reasons(diff)
            if after["coverage"]["missing"] or after["coverage"]["sample_count"]!=before["coverage"]["sample_count"]:
                failures.append("測定が不完全")
            def target(rep):
                return sum(x["role"]==role and (x["component"] or x["code"])==step["target"] for x in rep["issues"])
            old,new=target(before),target(after)
            if new>=old or (new and new>old*.8):failures.append("対象の改善が2割未満")
            if not foot_guard(before,after,step):failures.append("支持の可能性がある足の変化")
            if not failures and not dense(trial,diff,step):failures.append("コマ間の再検査")
            step.update(before=old,after=new,blocks=failures,edges=diff["mesh_edges"],
                        introduced=diff["introduced"],worsened=len(diff["worsened"]))
            step["examples"]=diff["worsened"][:2]
            if "subframes" in diff:
                dense_diff=diff["subframes"]
                check=dense_diff.get("transitions",dense_diff)
                step["refinement"]=check.get("refinement",1)
                step["dense_blocks"]=reasons(check)
                step["dense_examples"]=(check["new_examples"]+check["worsened"])[:2]
            attempts.append(step)
            if not failures:
                diff["local_search"]=log
                log["applied"]=role
                chosen=True
                return trial,after,diff,r.names[role]
        finally:
            if not chosen:
                if ad.action==trial:take_state.restore(r)
                if trial.users<=int(trial.use_fake_user):bpy.data.actions.remove(trial)
    if not attempts:
        log["skip"]="、".join(dict.fromkeys(x["reason"] for x in blocked))
