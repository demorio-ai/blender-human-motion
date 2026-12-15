"""Local, read-only presentation of measured observations and sampled joint positions."""
import json
import math
from pathlib import Path

PARTS = dict(hips="骨盤",spine="背骨",chest="胸",neck="首",head="頭",clavicle="鎖骨",
             upper_arm="上腕",forearm="前腕",hand="手首",thigh="太もも",shin="すね",foot="足首",
             toe="つま先",palm="手のひら",thumb="親指",index="人差し指",middle="中指",ring="薬指",pinky="小指")
LABELS = dict(held_cross="手持ち品の交差",held_drift="手持ち品のずれ",held_gap="保持面の未接触",
              held_floor="手持ち品と床",head_gap="頭と胴の接続",shoulder_gap="腕と胴の接続",wrist_rotation_bound="手首の総回転（内訳不明）",rom="可動域",wrist_coupling="手首の曲げと傾き",finger_coupling="指の連動",joint_coupling="関節の連動",
              palm="手のひらの向き",finger="指先の向き",acceleration="急な加減速",rotation_jump="急な回転",
              sole_patch="足裏のずれ",foot_slide="接地中の滑り",ground="接地高",sole_depth="床への沈み",sole_gap="足裏の浮き",
              lower_surface="部位間の面交差",limb_surface="腕と身体の交差",prop_surface="物体との交差",
              body_overlap="身体の重なり",mesh_strain="辺の伸縮",leg_posture="脚の姿勢",digit_surface="指の交差",
              grip_patch="箱との接触不足",grip_inside="箱へのめり込み",weight_transfer="片足支持の重心移動",stance_shift="両足支持の重心移動",balance="静止時の重心",
              hand_fold="指の折り込み",support_gap="支持の途切れ",elbow_guide="肘の通り道",trajectory="目標からのずれ")
COMPONENTS = dict(wrist_flexion="手首の曲げ",wrist_deviation="手首の傾き",wrist_twist="手首のひねり",
                  elbow_flexion="肘の曲げ",knee_flexion="膝の曲げ",hip_flexion="股関節の曲げ")
UNITS = {"deg":"°","deg/s":"°/秒","deg/s²":"°/秒²","ratio":"倍","triangle_pairs":"組","mm² deficit":"mm²不足"}


LABELS.update(grip_gap="指と物の距離",grip_slip="接点のずれ",grip_side="支える面",grip_space="添え手の位置",grip_cross="道具と支持物の交差")
LABELS.update(section_loss="胴の厚み減少",section_outside="骨の基準点の露出",
              back_inset="背中のくぼみ",limb_flatten="腕や脚のつぶれ",arm_offset="上腕と皮膚のずれ",flank_spread="脇の張り出し")

def part(role):
    name,_,side=role.partition(".")
    if name=="arm":name="upper_arm"
    if name=="torso":return "胴"
    base=name.rstrip("123")
    if base not in PARTS:return role
    return {"L":"左","R":"右"}.get(side,"")+PARTS[base]+name[len(base):]


def fmt(v):
    return f"{v:.5f}".rstrip("0").rstrip(".") or "0"


def reading(row):
    if row.get("intersection_origin"):
        label={"start":"開始時から","new":"途中で初出","recurrence":"再発","uncertain":"一部未測定"}
        return (part(row["role"])+" と "+part(row["component"])+"　"+
                label[row["intersection_origin"]]+f'　最大 {int(row["value"])}組の面が交差（深さは未測定）')
    if row["code"]=="back_inset" and "relative_inset_pct" in row:
        return f'背面の引き込み {row["rear_loss_pct"]:.1f}%、上下に比べ {row["relative_inset_pct"]:.1f} ポイント'
    if row["code"]=="section_loss" and "thickness_mm" in row:
        return f'厚み {row["reference_mm"]:.1f} → {row["thickness_mm"]:.1f} mm（{row["value"]:.1f}%減）'
    if row["code"]=="flank_spread" and "extent_mm" in row:
        return f'脇の片幅 {row["reference_mm"]:.1f} → {row["extent_mm"]:.1f} mm（{row["value"]:.1f}%増）'
    if row["code"]=="arm_offset":
        return f'上腕の長さに対し {row["value"]:.1f}% ずれ'
    if row["code"]=="section_outside":
        return f'胸の起点が表面より {row["value"]:.1f} mm 外側'
    if row["code"]=="mesh_strain" and "rest_mm" in row:
        kind="縮み" if row["length_ratio"]<1 else "伸び"
        info=""
        if row.get("later_edges") is not None:
            info=(f'　この時点で開始時にも超過 {row["at_start_edges"]}辺、'
                  f'開始時は範囲内 {row["later_edges"]}辺')
        return (f'{kind} {row["rest_mm"]:.3f} → {row["current_mm"]:.3f} mm'
                f'（{row["affected_edges"]}辺、最大変化 {row["largest_change_mm"]:.2f} mm）'+info)
    if row["code"]=="rom" and "allowed" in row:
        lo,hi=row["allowed"]
        return f'{row["angle_deg"]:.1f}°（目安 {lo:g}〜{hi:g}°）'
    if row["code"]=="grip_patch" and "area_mm2" in row:
        return f'{row["face"]}面 {fmt(row["area_mm2"])} mm²（必要 {fmt(row["minimum_mm2"])} mm²）'
    unit=row["unit"]
    k=1000 if unit=="m" else 1
    label="mm" if unit=="m" else UNITS.get(unit,unit)
    return f'{fmt(row["value"]*k)} {label}（基準 {fmt(row["threshold"]*k)} {label}）'


def intervals(rows):
    """Only group consecutive failing samples for one component and object."""
    groups=[]
    active={}
    for row in sorted(rows,key=lambda x:x["frame"]):
        key=tuple(row.get(k) for k in ("code","role","component","bone","object","mesh","severity","unit"))
        t=row["frame"]
        i=row.get("sample_index")
        prev=active.get(key)
        if prev is None or i is None or prev[0] is None or i-prev[0] not in (0,1):
            block={"start":t,"count":0,"peak":row}
            groups.append(block)
        else:block=prev[1]
        active[key]=(i,block)
        block["end"]=t
        block["count"]+=1
        peak=block["peak"]
        if row["value"]-row["threshold"]>peak["value"]-peak["threshold"]:block["peak"]=row
    def summary(block):
        x=block.pop("peak")
        who=part(x.get("region") or x["role"])
        reason=COMPONENTS.get(x.get("component")) or LABELS.get(x["code"],x["cause"])
        name=who+" · "+(reason.removeprefix("手首の") if who.endswith("手首") else reason)
        return dict(**block,peak=x["frame"],part=who,title=name,reading=reading(x),
                    **{k:x.get(k,"") for k in ("role","bone","code","component","object","severity","cause","fix")})
    return sorted(map(summary,groups),key=lambda b:(b["severity"]!="error",b["start"],b["title"]))


def strain_details(report):
    """Keep the primary issue counts intact. Surface non-peak edges for review."""
    parts=[]
    labels={"start":"開始時から","new":"途中で初出","recurrence":"再発",
            "reversed":"伸縮の逆転","uncertain":"開始時または途中に未測定"}
    for name,h in report.get("strain_history",{}).items():
        if not h["distinct_edges"] and h["measured"]==h["expected"] and not h["excluded_short_edges"]:
            continue
        counts=h["interval_counts"]
        text=f'{name}　{h["measured"]}/{h["expected"]} 時点'
        if h["start_observed"]:
            text+=f'　開始時 {h["at_start"]}辺　途中で初出 {counts.get("new",0)}辺'
            if h["measured"]>1:
                text+=f'　開始時からさらに伸縮 {h["worsened_from_start"]}辺'
        else:text+="　開始時は未測定"
        if counts.get("recurrence"):text+=f'　再発 {counts["recurrence"]}区間'
        if counts.get("uncertain"):text+=f'　経過不明 {counts["uncertain"]}区間'
        if h["excluded_short_edges"]:text+=f'　基準長が極小で対象外 {h["excluded_short_edges"]}辺'
        rows=[]
        for entry in sorted(h["intervals"],key=lambda x:(x["origin"]=="start",-x["peak_factor"]))[:80]:
            a,b=entry["vertices"]
            delta=entry.get("factor_increase_from_start")
            label=labels[entry["origin"]]
            if delta is not None and delta>1e-5:label+="・開始時より悪化"
            label+=f'　辺 {a}–{b}　{entry["rest_mm"]:.3f} → {entry["current_mm"]:.3f} mm'
            if entry.get("adjacent_area_ratio") is not None:
                label+=f'　隣接面積 {entry["adjacent_area_ratio"]*100:.1f}%'
            if entry.get("min_face_area_ratio") is not None:
                label+=f'　最小面積比 {entry["min_face_area_ratio"]*100:.1f}%'
            if entry.get("rest_bend_deg") is not None and entry.get("bend_deg") is not None:
                label+=f'　面の折れ角 {entry["rest_bend_deg"]:.1f}° → {entry["bend_deg"]:.1f}°'
            rows.append(dict(label=label,start=entry["start"],end=entry["end"],peak=entry["peak_frame"]))
        parts.append(dict(title=text,rows=rows,total=sum(counts.values()),omitted=h["omitted_intervals"]))
    return parts


def describe(report):
    metrics=report.get("metrics",{})
    coverage=report["coverage"]
    warnings=list(coverage["missing"])
    skin=report.get("body_shape",{})
    if skin.get("unavailable") and report.get("mesh_edges_per_frame"):
        warnings.append("体幹の断面は未測定。"+skin["unavailable"])
    shape_note=""
    if "sections" in skin:
        chest=skin["sections"]["chest"]
        lowest=chest.get("thinnest")
        if lowest:
            shape_note=(f'胸の厚み　基準 {chest["rest_mm"]:.1f} mm、最小 {lowest["thickness_mm"]:.1f} mm'
                        f'（F{fmt(lowest["frame"])}）')
        peaks=[x["peak"] for x in skin.get("flanks",{}).values() if x.get("peak")]
        if peaks:
            row=max(peaks,key=lambda v:v["growth_pct"])
            shape_note+=f'　脇の片幅の最大変化 {row["growth_pct"]:+.1f}%（F{fmt(row["frame"])}）'
        if skin.get("flank_omitted"):
            warnings.append("脇の基準を特定できない側　"+"、".join(skin["flank_omitted"]))
        if chest["observations"]<skin["expected"]:
            warnings.append(f'胸の断面を測れたのは {chest["observations"]}/{skin["expected"]} 時点')
        if skin.get("omitted"):
            warnings.append("断面の未測定箇所　"+"、".join(part(k) for k in skin["omitted"]))
    if report.get("scope")!="isolated_hand":
        first=report["frames"][0]
        start_jumps={x["role"] for x in report["issues"] if x["code"]=="rotation_jump"
                     and first<x["frame"]<=first+1}
        if len(start_jumps)>=3:
            warnings.append("開始直後に複数の関節が急回転。先頭が基準姿勢なら演技開始からも再検査してください")
        for s,hand in coverage.get("hands",{}).items():
            side="左" if s=="L" else "右"
            if not hand["wrist_samples"]:warnings.append(side+"手首の角度と指の屈曲は未測定")
            elif hand["reference"]=="ring1":warnings.append(side+"手は薬指側を基準に検査。親指と小指の屈曲は未測定")
            elif set(hand["unmeasured_bones"])-{"thumb1."+s}:
                warnings.append(side+"手の指屈曲に未測定箇所があります")
        support=report.get("support",{})
        if support.get("inferred_slide_flags"):
            warnings.append("接地を推定した足滑りの指摘があります。支持区間と床の移動を確認してください")
        if any(support.get("floor_velocity_m_s",[])):
            warnings.append("足滑りは指定した移動床を基準に測定")
        if report.get("hand_attachments"):
            warnings.append("手や腕に連動する別オブジェクトがあります。保持の意図と表示を確認　"+
                            "、".join(ob["name"] for ob in report["hand_attachments"]))
        held=report.get("held_items",{})
        if held.get("reason"):warnings.append(held["reason"])
        for name,item in held.get("items",{}).items():
            warnings.append(f'{name}　{item["samples"]}時点で手持ち品を検査。手首に対する最大のずれ {item["max_drift_mm"]:.3f} mm。指の握り方は別途確認')
        if report.get("head_attachment"):
            head=report["head_attachment"]
            warnings.append(f'独立した頭と胴の接続　{head["samples"]}時点。交差する三角形の組数は最小{head["min_pairs"]}。襟の形は目視でも確認')
        if coverage.get("com",{}).get("declared_landmarks"):
            warnings.append("重心は人物設定の目印を使った推定です。関節や手指の対応には使用していません")
        shift=report.get("stance_shift")
        joints=(shift or {}).get("landmarks",{})
        if joints.get("samples"):
            side="左" if shift["side"]=="L" else "右"
            warnings.append(f'左右の足首の中点から見た骨盤の変位　{side}向きを正として {joints["pelvis_toward_mm"]:.1f} mm。足の荷重は未測定')
        for side,row in report.get("shoulder_contour",{}).items():
            if row["samples"]:
                if "join_mm" in row:
                    warnings.append(f'胴と肩の境目 {side}　高低差の最大 {row["join_mm"]:.1f} mm。肩の外側の傾きは別に集計')
                warnings.append(f'肩の輪郭 {side}　正面のくぼみ最大 {row["notch_mm"]:.1f} mm、平均 {row["mean_notch_mm"]:.1f} mm。輪郭全体の局所高低差は最大 {row["step_mm"]:.1f} mm。斜めと背面も確認')
        for side,row in report.get("shoulder_attachment",{}).items():
            count=row["min_pairs"]
            if count is not None:
                warnings.append(f'独立した肩と胴の接続 {side}　{row["samples"]}時点で交差面は最少{count}組。付け根の外観を確認')
                if row.get("visible_samples"):
                    warnings.append(f'襟と袖の境目 {side}　{row["visible_samples"]}/{row["samples"]}時点を正面から測定。最大{row["join_mm"]:.1f} mm（{row["join_frame"]}コマ）。服の傾きも含む')
                if row.get("occluded_or_missing"):
                    warnings.append(f'襟と袖の境目 {side}　{row["occluded_or_missing"]}時点は判別できません。斜めと背面も確認')
        if shift and shift.get("samples"):
            side="左" if shift["side"]=="L" else "右"
            warnings.append(f'開始から中間までの推定重心　{side}へ {shift["toward_mm"]:.1f} mm。足にかかる力は未測定')
        for name in ("balance","weight_transfer"):
            if not metrics.get(name,{}).get("observations"):
                warnings.append(LABELS[name]+"は未測定")
        if report["frame_count"]==1:
            warnings.append("1コマのみ。滑りや動きの連続性は判定できません")
        if report.get("surface_floor",{}).get("source")=="inferred":
            warnings.append("床の高さは推定です")
        legs=coverage.get("leg_reference",{})
        if legs.get("basis")=="rest_segments":warnings.append("脚は骨軸比較。本人の中立は未測定")
        if legs.get("status")!="complete":warnings.append("股・膝の姿勢別比較に未測定があります")
    else:
        warnings.append("片手の指のみ。手首の角度と全身は対象外")
    extra=[s for s in report.get("unknown",[]) if s not in warnings]
    contacts=[]
    for cue in report.get("object_grips",[]):
        title=("右手" if cue["side"]=="R" else "左手")+"　"+cue["object"]+f'　F{cue["start"]}〜{cue["end"]}'
        zones=[]
        for digit in cue["digits"]:
            z=cue["zones"].get(digit,{})
            def reading_mm(key):
                value=z.get("max_"+key+"_mm")
                return "未測定" if value is None else fmt(value)+" mm"
            count=z.get("slip_samples",0)
            text=f'{part(digit)}　距離 {reading_mm("gap")}　ずれ {reading_mm("slip")}（{count}時点）'
            zones.append(dict(text=text,measured=count,requested=max(0,cue["samples"]-1),name=part(digit),
                              gap_mm=z.get("max_gap_mm"),slip_mm=z.get("max_slip_mm")))
        contacts.append(dict(title=title,name=cue["object"],zones=zones,gap=cue.get("gap_mm",2.),slip=cue.get("slip_mm",2.)))
        if cue["samples"]==1:warnings.append(title+"　1時点のみのためずれは未測定")
    grips=[]
    for cue in report.get("box_grasps",[]):
        ready=cue["required"]>0 and cue["samples"]==cue["required"]
        zones=[]
        for k,z in cue["zones"].items():
            measured=ready and z["minimum_mm2"] is not None
            state=("未測定" if not measured else "めり込み" if (z["max_inside_mm2"] or 0)>1e-5
                   else "不足" if z["below"] else "範囲内")
            zones.append(dict(key=k,label=part(k),state=state,minimum=z["minimum_mm2"],at=z["at"],face=z["face"],
                              below=z["below"],inside=z["max_inside_mm2"]))
        grips.append(dict(name=cue["object"],start=cue["start"],end=cue["end"],zones=zones,
                          band=cue["band_mm"],target=cue["min_area_mm2"],samples=cue["samples"],required=cue["required"]))
    strain=strain_details(report)
    if strain:shape_note="　".join([t for t in [shape_note]+[s["title"] for s in strain] if t])
    return dict(groups=intervals(report["issues"]),observations=len(report["issues"]),samples=coverage["sample_count"],
                strain=strain,
                missing=coverage["missing"],unmeasured=coverage.get("unmeasured",[]),warnings=warnings,other=extra,
                shape_note=shape_note,grips=grips,contacts=contacts,measures=[dict(code=k,name=LABELS.get(k,k),count=v["observations"],flagged=v["flagged"])
                                     for k,v in metrics.items()])


def preview_times(first,last,blocks):
    # Keep exact event peaks, both ends, and regular samples in a bounded review.
    size=last-first+1
    stride=max(1,math.ceil(size/241))
    times=set(range(first,last+1,stride))|{last}
    for b in blocks:
        if len(times)>=360:break
        if first<=b["peak"]<=last:times.add(b["peak"])
    return sorted(times)


class Review:
    def __init__(self):
        self.takes=[]
        self.positions=[]

    def capture(self,rig,report):
        import bpy
        from mathutils import Vector
        from animation import evaluated_pose
        from controls import tip
        from audit import hand_angles
        from rig import DIGITS
        scene=bpy.context.scene
        take=describe(report)
        if not self.takes:
            self.names=sorted(rig.names)
            self.tips=[(digit,side) for side in ("R","L") for digit in DIGITS
                       if digit+"3."+side in rig.names]
            self.sides=[s for s in ("R","L") if "forearm."+s in rig.names and rig.palm_reference(s)]
            if report.get("scope")=="isolated_hand":
                side=report["side"]
                self.names=[k for k in self.names if k.endswith("."+side) and k.split(".")[0].rstrip("123") in (*DIGITS,"hand")]
                self.tips=[pair for pair in self.tips if pair[1]==side]
                self.sides=[]
            peaks=[row for part in take["strain"] for row in part["rows"]]
            self.times=preview_times(*report["frames"],take["groups"]+peaks)
            self.targets=sorted(set(g["name"] for g in take["grips"]+take["contacts"]))[:4]
            self.origin=None
        saved=scene.frame_current,scene.frame_subframe
        data=[]
        try:
            for frame in self.times:
                scene.frame_set(math.floor(frame),subframe=frame%1)
                graph=bpy.context.evaluated_depsgraph_get()
                ob=rig.obj.evaluated_get(graph)
                bones=ob.pose.bones
                if self.origin is None:
                    self.origin=ob.matrix_world @ bones[rig.names.get("hips",rig.names[self.names[0]])].head
                def xyz(v):
                    return [round(c*scene.unit_settings.scale_length*1000,2) for c in (v-self.origin)]
                joints=[xyz(ob.matrix_world@bones[rig.names[k]].head) for k in self.names]
                pose=evaluated_pose(rig,ob)
                joints.extend(xyz(ob.matrix_world@tip(pose,d,s)) for d,s in self.tips)
                angles={s:[round(v,4) for v in hand_angles(rig,pose,s)] for s in self.sides}
                boxes=[]
                for name in self.targets:
                    obj=scene.objects.get(name)
                    if obj and obj.type=="MESH":
                        item=obj.evaluated_get(graph)
                        boxes.append([xyz(item.matrix_world@Vector(c)) for c in item.bound_box])
                data.append([joints,boxes,angles])
        finally:scene.frame_set(saved[0],subframe=saved[1])
        self.takes.append(take)
        self.positions.append(data)

    def index(self,rig,result):
        correction="before" in result
        report=result["before"] if correction else result
        ad=rig.obj.animation_data
        action=ad.action.name if ad and ad.action else ""
        info=dict(rig=rig.obj.name,source=result.get("original_action",action),frames=report["frames"],
                  fps=report["fps"],takes=self.takes,correct=correction)
        if correction:
            c=result["comparison"]
            reason=result.get("reason","")
            if not result["accepted"] and not reason:
                if result["status"]=="already_clear":reason="測定した範囲で指摘がないため変更していません"
                elif result["before"]["coverage"]["missing"]:reason="必要な検査に未測定の項目があります"
                elif c.get("subframes",{}).get("passed") is False:
                    reason="コマ間の再検査で改善を確認できず元のActionを維持"
                elif c["introduced"]:reason="補正候補に新しい指摘があるため元のActionを維持"
                elif c.get("mesh_edges",{}).get("new") or c.get("mesh_edges",{}).get("worsened"):
                    reason="補正候補でメッシュの伸縮が悪化したため元のActionを維持"
                else:reason="改善を確認できず元のActionを維持"
            search=c.get("local_search",{})
            steps=search.get("attempts",[])
            if steps and result["accepted"] and search.get("applied"):
                row=steps[-1]
                field=COMPONENTS.get(row["target"]) or LABELS.get(row["target"]) or {
                    "finger_flexion":"指の曲げ","ankle_flexion":"足首の曲げ"}.get(row["target"],row["target"])
                info["local_change"]=(f'{part(row["role"])}だけを補正。{field}の指摘は'
                                      f'{row["before"]}件から{row["after"]}件に減りました。')
            elif steps:
                blocks=list(dict.fromkeys(b for x in steps for b in x["blocks"]))
                reason+=f'。部分補正も{len(steps)}案を保留（{"、".join(blocks[:3])}）'
            elif search.get("skip") and not result["before"]["coverage"]["missing"]:
                reason+="。"+search["skip"]
            info.update(accepted=result["accepted"],active=result["active_action"],status=result["status"],
                        changed=result["changed_bones"] if result["accepted"] else [],
                        resolved=c["resolved"] if result["accepted"] else 0,
                        introduced=c["introduced"] if result["accepted"] else 0,
                        reason=reason,only_wrist=result.get("only_wrist"))
        return info

    def page(self,index):
        roles=self.names+[d+"4."+s for d,s in self.tips]
        raw=json.dumps(dict(index=index,roles=roles,times=self.times,points=self.positions),
                       ensure_ascii=False,allow_nan=False,separators=(",",":"))
        template=Path(__file__).with_name("inspection.html").read_text("utf8")
        return template.replace("__HM_DATA__",raw.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026"))
