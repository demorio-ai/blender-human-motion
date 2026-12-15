"""Measure evaluated poses. Distances in reports are converted to metres."""
from collections import Counter, defaultdict
import math
import time
import bpy
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree
from animation import action_meta, evaluated_pose
from controls import digit_vector, finger_axis, tip,cup_pad
from elbow import measure_guide
from intent import ANATOMY
from legs import bounds_for_style, leg_readings
from rig import DIGITS, SIDES, ZERO, angle, clamp, project, unit
import contact as surface_probe
import box_grip
import solid_contact
import box_rest
import lift_motion
import arm_return
import hand_clearance
import grip_surface
import object_grip
import contact_records
import facial

from body_profile import measure as body_measure, check_lengths, check_surfaces, head_angles

FAMILIES = ANATOMY["families"]
RULES = {
    "box_arm":("前腕が箱か台と交差している","持ち上げる前と放した後の腕の軌道を確かめる"),
    "box_thumb_top":("親指が箱の上に回っていない","親指の先と箱の上面を合わせる"),
    "box_palm":("握りで手のひらが箱の側面から離れている","親指だけに当たっていないか側面を確認し手首の位置を合わせる"),
    "box_thumb":("親指が箱の上面と側面から離れている","上端に合わせて手首の高さと親指を調整する"),
    "box_fingers":("親指以外の指が箱の側面を支えていない","離れた指の曲げ方と箱の奥行きを確認する"),
    "trajectory":("指定した軌道と関節位置が異なる","目標の距離、通過時刻、肘や膝の向きを確認する"),
    "surface_distance":("指定した面と部位が離れているか面を通過した","接触対象、面と手足の間隔を確認する"),
    "surface_drift":("支持点が対象物に対して移動した","接触区間と固定する対象を確認する"),
    "fit_floor":("倒立動作の途中で変形後の表面が床を通過","頭部と指先を含め支持高と回転の時刻を見直す"),
    "palm_patch":("指先だけでなく手掌本体の支持を確認できない","手首と前腕の角度、手掌と指先の支持高を合わせる"),
    "hand_support_height":("支持を指定した手の最低点と指定面が離れているか、面より下にある","指定した支持面の高さ、手の向き、肘と肩を確認する"),
    "hand_support_drift":("手で支える区間に手首が水平方向に動いた","手をつく区間や支点の移動が意図どおりか確認する"),
    "gaze_rotation":("眼球の実回転が指示から外れた","視線の左右、親の回転、両眼の制御を確認する"),
    "face_shape":("まぶた・視線の変形量が目標と異なる","選択中の表情Actionと左右のキーを確認する"),
    "limb_surface":("手・腕と対側の腕、頭または胴の変形後の面が交差","接点と通過中の軌道を調べ、手と肘を調整する"),
    "prop_surface":("手または指の変形後の面と指定物の面が交差","握る時刻と指ごとの曲げ方、物体の寸法を確認する"),
    "cup_digit":("カップを包む5指のうち、指定の指が側面から離れた","指ごとにカップとの隙間と面の交差を確認し、指の曲げ方と握り位置を調整する"),
    "grasp_clearance":("握る指定中に親指側または対向する指側が対象物から離れている","握る位置と親指の対立を確認。対象物と指の面が交差していないかも調べる"),
    "finger_surface":("付け根から皮膚上の指先への方向が目標と異なる","末節ボーンの軸、指節の中心、前腕と手首の向きを調べる"),
    "sole_depth":("変形後の靴底が床を通過","足首・膝の軌道と靴の厚みを照合する"),
    "sole_gap":("支持指定の足裏が床から浮く","支持区間と接地している靴底の部位を確認する"),
    "seat_depth":("着座部の衣服または身体が座面の内側で上面を通過","椅子を固定して腰の高さと膝を調整する"),
    "seat_gap":("着座時の衣服と座面が離れる","腰の位置と座面の高さを照合する"),
    "return_snap":("静かな立位へ戻る腕が短時間で大きく移動","手を戻す区間を取り、意図した速い引きと区別する"),
    "stance_drift":("静止した足に対する立位の終了位置が反復ごとに変化","前の動作の腰の傾きと移動距離を分ける"),
    "elbow_guide":("肘の曲がる向きが作者指定のガイドから外れた","手首の位置と手の向きを保って、肩から肘が通る方向を調整する"),
    "rom":("関節の単軸の演出許容域を超過","関節の親座標系で角度を戻す"),
    "leg_posture":("校正した脚の角度が、現在の姿勢に適用した演出用の範囲を超過","屈曲角・中立の測定条件と意図を確認し、対応する成分を補正する"),
    "wrist_rotation_bound":("掌の軸が不明でも手首の親に対する総回転が標準の組み合わせの上限を超える","骨の対応と手の初期角を確認。曲げ・偏位・ひねりの内訳は未測定"),
    "wrist_coupling":("手首の屈曲と偏位が同時に端域","二軸の合成角を抑える"),
    "finger_coupling":("握る区間でPIPとDIPの屈曲が不整合","把持の連動を見直す"),
    "rotation_jump":("隣接姿勢間の回転速度が大きい","前後の姿勢と意図を照合して補間する"),
    "acceleration":("回転の加速度が許容値を超過","一時的な飛びを平滑化する"),
    "palm":("観測した手掌法線と指示方向が異なる","前腕と手掌の向きを再調整する"),
    "finger":("指先の長軸と指示方向が異なる","指と手の向きを再調整する"),
    "foot_slide":("支持点が同じ接地区間の開始位置から移動","足首のIKを移動量だけ戻す"),
    "ground":("足底ランドマークと地面高の差","足首の高さを調整する"),
    "body_overlap":("非隣接部位のカプセルが重なる","腕または脚の軌道を離す"),
    "prop_overlap":("指定した閉じた物体の表面より内側にランドマーク","接点を表面へ戻す"),
    "balance":("静止支持面の外に推定重心がある","骨盤を支持面に寄せる"),
    "mesh_strain":("変形後の辺長に局所的な異常","ウェイト・補助骨と局所変形を点検する"),
    "contact_gap":("指定した掌の接点と物体表面が離れている","対象の表面へ手掌を合わせる"),
    "pinch_gap":("つまみの保持区間で母指と示指の先端が離れている","母指対立と示指屈曲を再計算する"),
    "joint_coupling":("複数軸の端域または分節への回転集中","近位関節の分担と姿勢を見直す"),
    "loop_pose":("ループの始点と終点の局所姿勢が一致しない","末尾の補間を始点の姿勢へ合わせる")
}


def twist(q, axis):
    a = math.degrees(2*math.atan2(Vector((q.x,q.y,q.z)).dot(axis),q.w))
    return (a+180)%360-180


def wrist_rotation_ceiling(style):
    """An outer bound on the existing axis tests, invariant to the unknown palm frame.

    For any candidate long axis the swing cosine equals cos(flex)*cos(deviation).
    Quaternion scalar magnitude = cos(swing/2)*cos(twist/2). This is a one-way
    rejection only. A smaller angle cannot certify a safe wrist pose.
    """
    ref=FAMILIES["wrist"]["reference"]
    flex,dev=[math.radians(min(180.,max(map(abs,ref[key]))*style+3.))
              for key in ("flexion","deviation")]
    roll=math.radians(min(180.,20*style+3.))
    cosine=min(math.cos(flex),math.cos(dev),math.cos(flex)*math.cos(dev))
    return math.degrees(2*math.acos(math.sqrt(.5*(1+cosine))*math.cos(roll*.5)))


def hand_angles(r,p,s):
    long,normal,radial = r.palm_axes(s)
    role = "hand."+s
    rel = p.parent_delta(role).inverted() @ p.delta(role)
    v = rel @ long
    along,palmar,side=v.dot(long),v.dot(normal),v.dot(radial)
    # Measure deviation from the flexion plane. A strongly flexed hand can point
    # backwards along the forearm with no radial or ulnar deviation at all.
    return (math.degrees(math.atan2(palmar,along)),
            math.degrees(math.atan2(side,math.hypot(along,palmar))),twist(rel,long))


def hinge_angle(r,p,role,direction,bend):
    rel = p.parent_delta(role).inverted() @ p.delta(role)
    axis = unit(direction)
    bend = unit(project(bend,axis))
    v = rel @ axis
    return math.degrees(math.atan2(v.dot(bend),v.dot(axis)))


def finger_angle(r,p,d,n,s):
    v = digit_vector(r,d,n,s)
    return hinge_angle(r,p,f"{d}{n}.{s}",v,finger_axis(r,d,n,s).cross(v))


def elbow_flexion(r,p,s):
    # An A-pose may already have a flexed elbow. Measure between the two
    # shafts in the transported flexion plane, not relative to the bind angle.
    arm="upper_arm."+s
    fore="forearm."+s
    upper=unit(r.point(fore)-r.point(arm))
    lower=p.delta(arm).inverted() @ (p.point("hand."+s)-p.point(fore))
    bend=project(r.front,upper)
    if bend.length<1e-5:
        return None
    return math.degrees(math.atan2(lower.dot(bend.normalized()),lower.dot(upper)))


def unit_distance(a,b,c,d):
    # Closest points on two finite line segments. Includes parallel and degenerate cases.
    u,v,w = b-a,d-c,a-c
    aa,bb,cc = u.dot(u),u.dot(v),v.dot(v)
    dd,ee = u.dot(w),v.dot(w)
    den = aa*cc-bb*bb
    t = clamp((aa*ee-bb*dd)/den,0,1) if den>1e-10 else 0
    s = clamp((bb*t-dd)/max(aa,1e-10),0,1)
    t = clamp((bb*s+ee)/max(cc,1e-10),0,1)
    s = clamp((bb*t-dd)/max(aa,1e-10),0,1)
    return a+u*s,c+v*t


def shin_overlap(r,p):
    left,right = unit_distance(p.point("shin.L"),p.point("foot.L"),p.point("shin.R"),p.point("foot.R"))
    delta = left-right
    depth = max(0,r.height*.043-delta.length)
    direction = delta.normalized() if delta.length > 1e-6 else p.delta("hips") @ r.left
    return depth, direction*depth


def inside_surface(tree,point,bounds):
    low,high=bounds
    if any(point[i]<low[i] or point[i]>high[i] for i in range(3)): return False
    # Oblique rays avoid classifying a point beyond the rim of a hollow prop as inside.
    # The majority also handles an isolated ray through a shared mesh edge.
    inside=0
    for ray in ((.87,.33,.21),(-.27,.91,.17),(.13,-.35,.93)):
        direction=Vector(ray).normalized()
        start=point
        hits=0
        for _ in range(128):
            hit,_,face,_=tree.ray_cast(start,direction)
            if face is None: break
            hits+=1
            start=hit+direction*max(1e-7,(high-low).length*1e-6)
        inside+=hits%2
    return inside>=2


COM_SEGMENTS=(("upper_arm","upper_arm","forearm"),("forearm","forearm","hand"),
              ("hand","hand","middle1"),("thigh","thigh","shin"),("shin","shin","foot"),("foot","foot","toe"))
MIN_COM_MASS=.94

def com_coverage(r,markers=None):
    table=ANATOMY["segment_mass_and_proximal_com"]
    available=set(r.names).union(markers or {})
    unavailable={}
    share=0.
    for s in SIDES:
        for family,a,b in COM_SEGMENTS:
            missing=[k+"."+s for k in (a,b) if k+"."+s not in available]
            if missing:unavailable[family+"."+s]=missing
            else:share+=table[family][0]
    missing=[k for k in ("hips","neck","head") if k not in available]
    for name in ("trunk","head_neck"):
        if missing:unavailable[name]=missing
        else:share+=table[name][0]
    result=dict(model="segment_mass_and_proximal_com",covered_mass=round(share,6),
                required_mass=MIN_COM_MASS,missing_roles=unavailable,usable=share>=MIN_COM_MASS)
    if markers:
        result.update(declared_landmarks=markers,original_coverage=com_coverage(r)["covered_mass"])
    return result

def measure_com(r,p,profile=None,markers=None):
    table = ANATOMY["segment_mass_and_proximal_com"]
    head_offset=r.height*.075
    if profile and profile.get("head_span_m") and profile["ready"]:
        head_offset=profile["head_span_m"]*.5/profile["m_per_local_up"]
    terms = []
    declared={}
    if markers:
        from character import LANDMARK_LINKS
        for role,t in markers.items():
            base=LANDMARK_LINKS[role]
            bone=r.obj.data.bones[r.names[base]]
            declared[role]=p.point(base)+p.delta(base) @ ((bone.tail_local-bone.head_local)*t)
    for s in SIDES:
        for family,a,b in COM_SEGMENTS:
            a,b = a+"."+s,b+"."+s
            if a in r.names and b in r.names: terms.append((p.point(a),p.point(b),*table[family]))
            elif a in r.names and b in declared:terms.append((p.point(a),declared[b],*table[family]))
    if "head" in r.names and "hips" in r.names and ("neck" in r.names or "neck" in declared):
        neck=declared["neck"] if "neck" in declared else p.point("neck")
        terms += [(p.point("hips"),neck,*table["trunk"]),
                  (neck,p.point("head")+p.delta("head") @ (r.up*head_offset),*table["head_neck"])]
    if sum(x[2] for x in terms)<MIN_COM_MASS: return None
    return sum((a.lerp(b,f)*m for a,b,m,f in terms),ZERO.copy())/sum(x[2] for x in terms)


def support_error(com, points):
    indices = geometry.convex_hull_2d([p.xy for p in points])
    hull = [points[i].xy for i in indices]
    signs, distances = [],[]
    for a,b in zip(hull,hull[1:]+hull[:1]):
        edge = b-a
        rel = com.xy-a
        signs.append(edge.x*rel.y-edge.y*rel.x)
        distances.append((rel-edge*clamp(edge.dot(rel)/max(edge.length_squared,1e-10),0,1)).length)
    return 0.0 if all(x>=-1e-9 for x in signs) or all(x<=1e-9 for x in signs) else min(distances)


import integrity
import offer_check
import finger_opening
RULES.update(finger_opening.RULES)
RULES.update(integrity.RULES)
RULES.update(solid_contact.RULES)
RULES.update(box_rest.RULES)
RULES.update(lift_motion.RULES)
RULES.update(arm_return.RULES)
RULES.update(hand_clearance.RULES)
RULES.update(grip_surface.RULES)
RULES.update(object_grip.RULES)
RULES["stance_shift"]=("指定側へ推定重心が移っていない","両足の位置と骨盤の移動方向を確認")
RULES["shoulder_gap"]=("独立した腕パーツが胴体から離れた","肩の位置と付け根の接続を確認")
RULES["head_gap"]=("独立した頭と胴の接続を確認できない","頭の移動を戻し、襟と頭の下端を確認")
RULES.update(offer_check.RULES)
RULES["wrist_seam"]=("白い人形の手首の球が接合部の範囲を外れた","手首の中心と接合部の半径、ウェイトを確認する")
RULES["sole_patch"]=("床の近くに留まる足裏の同じ頂点が水平方向に移動","接地の前後、足首の位置と回転、足指・靴の変形、床の指定を確認する")
RULES["support_gap"]=("踏み替えで支持足の指定が途切れている","両足が着くコマを確保して支持脚の指定をつなぎ、足裏と床の距離を再検査する")
RULES["fist_gap"]=("拳の指先が掌から、または親指が人差し指・中指から離れている","小指側から順番に握り、親指を丸めた指の外に寄せる")
RULES["pinch_surface"]=("親指と人差し指の末節の表面が離れている","ボーン先端だけでなく、変形後の指の腹が合うように母指対立を調整する")
RULES["pinch_cross"]=("つまむ指の末節の表面が交差","親指と人差し指の閉じ過ぎを戻し、両指の面を離す")
RULES["hand_fold"]=("同じ指または掌の中で隣接しない面が交差","指の曲がりと頂点のウェイトを確認し、関節内側の折り込みを補正する")
RULES["digit_surface"]=("異なる指どうし、または指と掌の表面が交差","該当する2領域の指の開き、曲げる順番、頂点ウェイトを確認する")


RULES.update({
    "chain_stretch":("肩から手または股から足が実測した二節の長さを超過","伸縮制御と到達目標を確認"),
    "fit_surface":("手と前腕・前腕とすね・左右のすねの表面で三角形が交差","袖口と手の位置や手足の軌道を確認"),
    "character_limit":("作品で指定した角度の範囲外","演技用の関節範囲を確認")})


import body_shape
import held_items
RULES.update(held_items.RULES)
RULES.update(body_shape.RULES)


class Audit:
    def __init__(self,r,style=1.0):
        self.r = r
        self.style = style
        self.rows = []
        self.samples = defaultdict(list)
        from strain_history import Intersections
        self.intersections=Intersections()
        self.sample_index=None
        self.posterior={s:dict(screened=0,applicable=0) for s in SIDES}
        self.hits = Counter()
        self.unknown = set()
        self.leg_measurements = {}
        self.character_limits = {}
        self.hands={side:dict(reference=r.palm_reference(side),wrist_samples=0,rotation_only_samples=0,finger_samples={})
                    for side in SIDES}
        self.segments = None
        self.elbow_skipped = []
        self.elbow_readings = []

    def legs(self, f, p, side):
        for joint in ("hip", "knee"):
            if (joint, side) not in self.r.leg_axes:
                self.unknown.add(f"{joint}.{side} の脚軸を同定できません")
        readings = self.segments.readings(p,side) if self.segments else leg_readings(p,side)
        for joint, flexion, checks in readings:
            role = ("thigh." if joint=="hip" else "shin.")+side
            if self.segments:self.segments.observe(role,flexion)
            if flexion is not None:
                bounds = FAMILIES["knee"]["reference"]["flexion"] if joint == "knee" else ANATOMY["screening"]["hip"]
                self.limits(f,role,joint+"_flexion",flexion,bounds)
            for component, (angle, center, offsets, source, reason) in checks.items():
                stats = self.leg_measurements.setdefault(role+"/"+component, {
                    "measured": 0, "compared": 0, "flagged": 0, "min_deg": None, "max_deg": None,
                    "skipped": {}, "sources": {}, "uncompared": []})
                if angle is not None:
                    stats["measured"] += 1
                    a = round(angle, 5)
                    stats["min_deg"] = a if stats["min_deg"] is None else min(a, stats["min_deg"])
                    stats["max_deg"] = a if stats["max_deg"] is None else max(a, stats["max_deg"])
                if reason:
                    stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1
                    stats["uncompared"].append(f)
                    self.unknown.add(f"{role}/{component}: {reason}")
                    continue
                lo, hi = bounds_for_style(center, offsets, self.style)
                excess = max(lo-angle, angle-hi, 0)
                stats["compared"] += 1
                stats["sources"][source] = stats["sources"].get(source, 0) + 1
                stats["flagged"] += int(excess > 1e-5)
                self.record("leg_posture", f, role, excess, 0, "deg", component=component,
                            **({"basis":"rest_segments","inspection_only":True} if self.segments else {}),
                            angle_deg=round(angle, 5), allowed=[round(lo, 4), round(hi, 4)],
                            flexion_deg=round(flexion, 4) if flexion is not None else None,
                            neutral_deg=round(center, 4), source=source)

    def record(self,code,f,role,value,limit,unit_name,*,component="",severity="warning",**extra):
        # Contact probes can return NumPy scalars. Keep the report JSON-safe.
        value,limit=float(value),float(limit)
        if self.sample_index is not None and code in ("limb_surface","lower_surface","fit_surface"):
            initial,origin=self.intersections.observe(self.sample_index,f,code,role,component,value)
            extra.update(initial_pairs=initial,intersection_origin=origin)
        self.samples[code].append(value)
        if value<=limit+1e-5: return
        self.hits[code]+=1
        extra={k:v.item() if hasattr(v,"item") and getattr(v,"ndim",None)==0 else v for k,v in extra.items()}
        cause,fix = RULES[code]
        self.rows.append(dict(code=code,frame=f,role=role,bone=self.r.names.get(role,role),
                              component=component,severity=severity,value=round(value,6),
                              threshold=round(limit,6),unit=unit_name,cause=cause,fix=fix,**extra))

    def custom_limit(self, f, role, component, value):
        if component in self.character_limits:
            low,high=self.character_limits[component]
            self.record("character_limit",f,role,max(0.,low-value,value-high),0.,"deg",
                        component=component,angle_deg=round(value,4),allowed=[low,high])
    def limits(self, f, role, component, value, bounds):
        self.custom_limit(f,role,component,value)
        lo,hi = bounds
        # Small pose/landmark and numerical tolerance. Style modifies the animation envelope.
        lo = lo*self.style-3
        hi = hi*self.style+3
        self.record("rom",f,role,max(lo-value,value-hi,0),0,"deg",component=component,
                    severity="error",angle_deg=round(value,4),allowed=[round(lo,3),round(hi,3)])

    def joints(self,f,p,meta,world):
        r = self.r
        for role,family in (("spine","spine"),("chest","spine"),("neck","neck"),("head","neck")):
            if role not in r.names: continue
            rel = p.parent_delta(role).inverted() @ p.delta(role)
            magnitude = 2*math.degrees(math.acos(clamp(abs(rel.w),0,1)))
            neutral_limit = 45 if family=="spine" else 85
            self.record("joint_coupling",f,role,magnitude,neutral_limit*self.style,"deg",component="segment_rotation")
        for s in SIDES:
            guide = meta.get("elbow_guides", {}).get(s)
            if guide is not None:
                deviation, reason = measure_guide(p, s, guide, world)
                self.elbow_readings.append({"frame":f,"side":s,"signed_error_deg":round(deviation,5) if deviation is not None else None,
                                            "tolerance_deg":guide.get("tolerance_deg",6),"reason":reason})
                if reason:
                    self.elbow_skipped.append({"frame":f, "side":s, "reason":reason})
                    self.unknown.add(s+"の肘ガイド: "+reason)
                else:
                    self.record("elbow_guide", f, "forearm."+s, abs(deviation),
                                guide.get("tolerance_deg",6), "deg", signed_error_deg=round(deviation,5))
            self.legs(f, p, s)
            if all(k+"."+s in r.names for k in ("forearm","hand","upper_arm")):
                upper = "upper_arm."+s
                upper_dir = unit(p.parent_delta(upper).inverted() @ (p.point("forearm."+s)-p.point(upper)))
                self.posterior[s]["screened"]+=1
                if upper_dir.dot(r.front)<0 and abs(upper_dir.dot(r.left))<.55:
                    self.posterior[s]["applicable"]+=1
                    extension = math.degrees(math.atan2(-upper_dir.dot(r.front),-upper_dir.dot(r.up)))
                    self.record("joint_coupling",f,upper,extension,45*self.style,"deg",component="posterior_extension")
                role = "forearm."+s
                d = r.point("hand."+s)-r.point(role)
                rel = p.parent_delta(role).inverted() @ p.delta(role)
                flexion=elbow_flexion(r,p,s)
                if flexion is None:
                    self.unknown.add(s+"の肘屈曲面を同定できません")
                else:
                    self.limits(f,role,"elbow_flexion",flexion,FAMILIES["elbow"]["reference"]["flexion"])
                self.limits(f,role,"forearm_twist",twist(rel,unit(d)),FAMILIES["forearm"]["reference"]["twist"])
            hand=self.hands[s]
            if hand["reference"]:
                hand["wrist_samples"]+=1
                if hand["reference"]=="ring1":
                    self.unknown.add(s+"の掌は薬指側を基準にした参考値。小指・親指の屈曲は未測定。指と手首の自動補正対象外")
                role = "hand."+s
                flex,dev,roll = hand_angles(r,p,s)
                ref = FAMILIES["wrist"]["reference"]
                for k,value,bounds in (("wrist_flexion",flex,ref["flexion"]),("wrist_deviation",dev,ref["deviation"]),
                                       ("wrist_twist",roll,[-20,20])):
                    self.limits(f,role,k,value,bounds)
                ellipse = math.hypot(flex/(70 if flex>=0 else 60),dev/(20 if dev>=0 else 30))
                self.record("wrist_coupling",f,role,ellipse,1.08*self.style,"ratio")
                for d in DIGITS:
                    if d=="thumb" and (hand["reference"]!="pinky1" or "thumb1."+s not in r.names):continue
                    values = []
                    for n in (1,2,3):
                        finger = f"{d}{n}.{s}"
                        if finger not in r.names or (n<3 and f"{d}{n+1}.{s}" not in r.names): continue
                        family = "thumb"+str(n) if d=="thumb" else ("mcp","pip","dip")[n-1]
                        try:a = finger_angle(r,p,d,n,s)
                        except ValueError:
                            self.unknown.add(finger+" の屈曲軸を測れません")
                            continue
                        values.append(a)
                        ref_f = FAMILIES[family]["reference"].get("flexion")
                        if ref_f:
                            self.limits(f,finger,"finger_flexion",a,ref_f)
                            checks=hand["finger_samples"]
                            checks[finger]=checks.get(finger,0)+1
                    if d!="thumb" and len(values)==3 and ((meta.get("motion") in ("fist","hold") and values[1]>20) or
                            any(c.get("role")=="hand."+s and c.get("grasp")=="box-side" for c in meta.get("planes",{}).values())):
                        self.record("finger_coupling",f,f"{d}3.{s}",abs(values[2]-values[1]*ANATOMY["fist_dip_pip_ratio"][d]),28*self.style,"deg")
                targets = meta.get("targets",{}).get(s,{})
                if "bearing" in targets:
                    self.record("bearing",f,role,angle(world.to_3x3()@(p.delta(role)@r.palm_axes(s)[0]),
                        Vector(targets["bearing"])),10*self.style,"deg")
                if targets.get("pinch") and "thumb3."+s in r.names and "index3."+s in r.names:
                    self.record("pinch_gap",f,role,(world.to_3x3() @ (tip(p,"thumb",s)-tip(p,"index",s))).length*
                                bpy.context.scene.unit_settings.scale_length,.009*r.height*sum(world.to_scale())/3*bpy.context.scene.unit_settings.scale_length,"m")
                for key in ("palm","finger"):
                    if key not in targets: continue
                    if key=="finger" and not all("index"+n+"."+s in r.names for n in ("2","3")):
                        self.unknown.add("指先方向：中節または末節ボーンなし"); continue
                    v = (p.delta(role) @ r.palm_axes(s)[1] if key=="palm" else
                         p.point("index3."+s)-p.point("index2."+s))
                    if v.length<1e-7:
                        self.unknown.add(s+"の方向を測る区間長が不足"); continue
                    self.record(key,f,role,angle(world.to_3x3() @ v,Vector(targets[key])),10*self.style,"deg")
            else:
                self.unknown.add("手掌・指：" + s + "のランドマーク不足")
                role="hand."+s
                fore="forearm."+s
                if (role in r.names and fore in r.names and r.parents[r.names[role]]==r.names[fore]
                        and (r.point(role)-r.point(fore)).length>1.e-6):
                    q=(p.parent_delta(role).inverted() @ p.delta(role)).normalized()
                    total=math.degrees(2*math.atan2(Vector((q.x,q.y,q.z)).length,abs(q.w)))
                    hand["rotation_only_samples"]+=1
                    self.record("wrist_rotation_bound",f,role,total,wrist_rotation_ceiling(self.style),
                                "deg",component="rotation_only")
            if all(k+"."+s in r.names for k in ("foot","toe")):
                role = "foot."+s
                d = r.point("toe."+s)-r.point(role)
                self.limits(f,role,"ankle_flexion",hinge_angle(r,p,role,d,r.up),ANATOMY["screening"]["ankle"])

    def overlaps(self,f,p,metres):
        r = self.r
        if not all(n in r.names for n in ("hips","chest")): return
        for s in SIDES:
            for a,b in (("forearm","hand"),("hand","middle1")):
                a,b = a+"."+s,b+"."+s
                if a not in r.names or b not in r.names: continue
                near,body = unit_distance(p.point(a),p.point(b),p.point("hips"),p.point("chest"))
                depth = max(0,.087*r.height-(near-body).length)
                self.record("body_overlap",f,a,depth*metres,.006*r.height*metres,"m",
                            push=list((near-body).normalized()*depth))
        if all(k+"."+s in r.names for k in ("shin","foot") for s in SIDES):
            depth,push = shin_overlap(r,p)
            self.record("body_overlap",f,"shin.L",depth*metres,r.height*.005*metres,"m",push=list(push))


def mesh_reference(r,unavailable=None):
    out = []
    for obj in bpy.context.scene.objects:
        if obj.type!="MESH" or obj.find_armature()!=r.obj: continue
        mesh = obj.data
        edges = np.empty(len(mesh.edges)*2,dtype=np.int32)
        mesh.edges.foreach_get("vertices",edges)
        edges = edges.reshape(-1,2)
        points = np.empty(len(mesh.vertices)*3,dtype=np.float32)
        mesh.vertices.foreach_get("co",points)
        points = points.reshape(-1,3)
        lengths = np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
        valid = np.isfinite(lengths) & (lengths>1e-5)
        if unavailable is not None:
            if not np.isfinite(points).all() or not np.isfinite(lengths).all():
                unavailable.add("メッシュ："+obj.name+" の基準座標が不正です")
            elif len(edges) and not valid.any():
                unavailable.add("メッシュ："+obj.name+" の全ての辺が短すぎて測定できません")
        if valid.any(): out.append((obj,len(mesh.vertices),edges[valid],lengths[valid]))
    return out


def sample_metadata(frames,overrides,f):
    def at(i):
        return {**frames.get(str(i),{}),**overrides.get(str(i),{})}
    u=f-math.floor(f)
    a=at(math.floor(f))
    if f==math.floor(f):return a
    b=at(math.ceil(f))
    if "facial" in a and a.get("event")==b.get("event"):
        following={(c.get("bone"),c.get("mesh"),c.get("shape")):c for c in b.get("facial",[])}
        a["facial"]=[dict(c,value=(1-u)*c["value"]+u*following.get((c.get("bone"),c.get("mesh"),c.get("shape")),c)["value"])
                     for c in a["facial"]]
    # Don't invent a target in a transition or plant the foot during take-off.
    for key in ("targets","elbow_guides","hand_support","lap_support"):
        if key in a:
            a[key]={s:v for s,v in a[key].items() if b.get(key,{}).get(s)==v}
    # A tighter check on just one key must not punch a hole in the
    # continuous hold on the Action. Only reinstate matching saved endpoints.
    if overrides:
        left=frames.get(str(math.floor(f)),{}).get("lap_support",{})
        right=frames.get(str(math.ceil(f)),{}).get("lap_support",{})
        for side,cue in left.items():
            if right.get(side)==cue:
                a.setdefault("lap_support",{}).setdefault(side,cue)
    for key in ("trajectory","planes"):
        if key not in a:continue
        merged={}
        for k,goal in a[key].items():
            following=b.get(key,{}).get(k)
            if not following:continue
            entry=goal.copy()
            for vector in ("center","world"):
                if vector in goal:entry[vector]=list(Vector(goal[vector]).lerp(Vector(following[vector]),u))
            merged[k]=entry
        a[key]=merged
    if "contacts" in a or "contacts" in b:
        a["contacts"]=sorted(set(a.get("contacts",[]))&set(b.get("contacts",[])))
    a["dynamic"]=a.get("dynamic",False) or b.get("dynamic",False)
    if a.get("event")==b.get("event") and "phase" in a and "phase" in b:
        a["phase"]=a["phase"]*(1-u)+b["phase"]*u
    return a


def inspect(r, frame_range=None, constraints=None, style=1.0, meshes=True, *, leg_rest_axes=False, comparison_times=None, strain_check=None, arm_path=None):
    start_time = time.perf_counter()
    r.require()
    scene = bpy.context.scene
    first,last = frame_range or (scene.frame_start,scene.frame_end)
    if first>last or last-first>24000: raise ValueError("フレーム範囲を確認してください（最大24001フレーム）")
    saved = scene.frame_current,scene.frame_subframe
    ad=r.obj.animation_data
    record_errors=set()
    try:meta=action_meta(r)
    except (TypeError,ValueError,RecursionError):
        meta={}
        record_errors.add("Actionのメタデータを読み取れません")
    meta,constraints=contact_records.prepare(meta,ad.action if ad else None,
        r.obj.get("hm_bundled_actor") and r.obj.get("white_figure"),constraints or {},record_errors)
    facial.prepare(r,meta,ad.action if ad else None,constraints["frames"],record_errors)
    frames=meta["frames"]
    audit = Audit(r,style)
    authored=meta.get("body_fit")
    shoulder_parts=isinstance(authored,dict) and "separate_shoulders_m" in authored
    shifted_cap=isinstance(authored,dict) and "cap_offset_m" in authored
    shoulder_parts=shoulder_parts or shifted_cap
    rolling_head=isinstance(authored,dict) and ("tilt_support" in authored or "head_clearance" in authored)
    head_joint=dict(samples=0,min_pairs=None,max_pairs=0)
    attachment={s:dict(samples=0,min_pairs=None,max_pairs=0) for s in SIDES}
    fitted=bool(constraints.get("held_items") or constraints.get("body_fit") or isinstance(authored,dict))
    import character
    constraints=character.resolve(authored,constraints)
    profile=body_measure(r,constraints.get("body_type","auto")) if fitted else None
    spring=fitted and any(isinstance(row,dict) and row.get("motion")=="handspring" for row in frames.values())
    interval=authored.get("hand_interval_frames") if spring and isinstance(authored,dict) else None
    if spring and r.obj.get("hm_auto_rig"):
        constraints["check_digit_surfaces"]=True
    if interval is not None and (not isinstance(interval,list) or len(interval)!=2 or not all(
            type(k) in (float,int) and math.isfinite(k) for k in interval) or interval[0]>=interval[1]):
        raise ValueError("保存した手の支持区間が不正です")
    if fitted:
        if not constraints.get("character_limits"):audit.unknown.add("作品個別の可動域は未指定。標準の検査のみ")
        if first==last:
            audit.unknown.add("単一姿勢のため足滑りと継続的な靴底移動は未測定")
        elif meshes and "floor_z" in constraints and not any(constraints.get("floor_velocity_m_s",())):
            constraints["check_sole_patches"]=True
        audit.unknown.update(profile["warnings"])
    if constraints.get("character_limits"):
        from body_profile import validate_limits
        audit.character_limits=validate_limits(constraints["character_limits"])
    if leg_rest_axes:
        if r.leg_profile:
            raise ValueError("既存の脚校正があります。骨軸で上書きできません")
        from segment_axes import Segments
        audit.segments=Segments(r)
    for row in constraints.get("elbow_reference_skipped",[]):
        if first <= row["frame"] <= last:
            audit.elbow_skipped.append(row)
            audit.elbow_readings.append({**row, "signed_error_deg":None,"tolerance_deg":None})
            audit.unknown.add(row["side"]+"の肘ガイド: "+row["reason"])
    audit.unknown.update(meta.get("unknown",[]))
    fps = scene.render.fps/scene.render.fps_base
    metres = scene.unit_settings.scale_length
    markers=character.check_markers(r,constraints.get("com_landmarks",{}))
    com_scope=com_coverage(r,markers)
    from shoulder_fit import hand_attachments
    carried=hand_attachments(r,scene.objects) if fitted else []
    divisions=2 if constraints.get("half_frames") else 1
    rate=fps*divisions
    previous, velocities,anchors,first_rot = {},{},{},{}
    # Reconstructing child-local FK by subtracting two single-precision
    # world rotations magnifies parent noise in subframe acceleration.
    # Use evaluated local channels only on an ordinary FK chain, and only
    # if they agree with the evaluated matrices (including scale inheritance).
    direct_fk=not r.constraints and not any(b.constraints for b in r.obj.pose.bones)
    rolling = {}
    if meta.get("rolling_support"):
        from stride import soles
        rolling = soles(r)
    last_com, last_velocity = None, None
    shift=None
    landmarks={}
    sequence=meta.get("sequence",[])
    if (isinstance(authored,dict) and len(sequence)==1 and sequence[0].get("motion")=="weight"
            and sequence[0].get("side") in SIDES):
        shift={"side":sequence[0]["side"],"samples":0,"load_measured":False}
        shift["observed_offsets_mm"]={}
        shift_base=None
        ticks=sorted(int(k) for k in frames if str(k).lstrip("-").isdigit())
        if len(ticks)>1:
            shift.update(start=ticks[0],middle=ticks[len(ticks)//2])
    kinetics = {"peak_com_speed_m_s":0.0,"peak_com_acceleration_m_s2":0.0,"measured_transitions":0}
    previous_hand = {}
    wrist_anchors = {}
    surface_anchors = {}
    skin_anchors = {}
    hand_phrasing = {side:{"transitions":0,"path_heights":0.0,"peak_speed_heights_s":0.0,"peak_frame":None}
                     for side in SIDES if "hips" in r.names and "hand."+side in r.names}
    import mesh_strain
    reference_gaps=set()
    mesh_data = mesh_reference(r,reference_gaps) if meshes else []
    references={o:mesh_strain.Reference(o) for o,*_ in mesh_data}
    contour=None
    if isinstance(authored,dict) and meshes and "clavicle.L" in r.names:
        from shoulder_contour import find_caps,Contour
        shells=find_caps(r,scene.objects)
        if shells:
            contour=Contour(r,shells,profile["m_per_local_up"])
    sections,section_reason = body_shape.choose(r,list(references))
    if section_reason and meshes:audit.unknown.add("体幹断面の未測定："+section_reason)
    probes=surface_probe.measurements(r,[obj for obj,*_ in mesh_data])
    hand_missing=set()
    pinch,fist=(surface_probe.HandContact(k,frames,constraints.get("frames",{}),ad.action if ad else None,
                    meta.get("sequence",[]),hand_missing) for k in ("pinch","fist"))
    opening_specs=finger_opening.validate(constraints.get("hand_openings",[]))
    tool_plan,tool_objects,tool_pairs=object_grip.plan(meta,ad.action if ad else None,constraints,record_errors)
    check_digits=bool(tool_plan) or constraints.get("check_digit_surfaces",False) or pinch.active or fist.active or bool(opening_specs) or bool(meta.get("rest_digits"))
    if check_digits:
        import digit_surface
        tags={obj:digit_surface.labels(probes.get(obj.name,{}),count) for obj,count,*_ in mesh_data}
        raw_digits=digit_surface.raw_reference(tags,metres)
    plain_heads=[o for o in scene.objects if o.type=="MESH" and o.get("hm_plain_head")
                 and not o.hide_render and (o.parent==r.obj or o.find_armature()==r.obj)] if meshes else []
    floor_base=constraints.get("floor_z",0.)
    surface_floor_known=("floor_z" in constraints or bool(r.obj.get("hm_bundled_actor")))
    if not surface_floor_known and probes:
        reference=surface_probe.reference_floor(probes)
        if reference is not None:floor_base=reference
        audit.unknown.add("床の指定なし。靴底の深さは初期メッシュからの相対値。実際の床は floor_z で指定")
    evidence=[]
    initial_stand=None
    last_wrist={}
    sequence=meta.get("sequence",[])
    seat_names={x["object"] for x in sequence if x.get("motion") in ("sit","rise") and x.get("object")}
    if not mesh_data: audit.unknown.add("メッシュの辺伸縮：評価対象なし")
    explicit_props = set(constraints.get("objects",[]))
    if constraints.get("seat"):explicit_props.add(constraints["seat"])
    declared,holds=integrity.plan(meta,frames,constraints.get("frames",{}))
    declared.update(tool_objects)
    explicit_props.update(q["object"] for q in tool_plan if q["kind"]=="custom")
    clearance_plan=hand_clearance.validate(constraints.get('hand_clearances',[]))
    explicit_props.update(q['object'] for q in clearance_plan)
    grip_plan=grip_surface.plan(constraints.get('box_grasps',[]),meta,first,last,record_errors)
    explicit_props.update(q['object'] for q in grip_plan if q['source']=='specified')
    if constraints.get('objects') and not grip_plan:
        audit.unknown.add('物体名の指定だけでは両手の握りは未検査。箱を支える場合は box_grasps で区間と面を指定')
    lift_plan=lift_motion.validate(constraints.get('box_lifts',[]))
    explicit_props.update(spec['object'] for spec in lift_plan)
    rests=box_rest.plan(meta,ad.action if ad else None,constraints.get("box_rests",[]),first,last,record_errors)
    pairs=solid_contact.pairs(constraints.get('box_pairs',[]),holds,declared)
    paired={frozenset(pair) for pair in pairs}
    for rest in rests:
        pair=rest.obj,rest.support
        declared.update(pair)
        if frozenset(pair) not in paired:
            pairs.append(pair)
            paired.add(frozenset(pair))
    explicit_props.update(k for row in constraints.get('box_pairs',[]) for k in row)
    prop_names = []
    grasp_props=set(meta.get("grasp_props",[]))
    for name in sorted({i["object"] for i in meta.get("sequence",[]) if "object" in i} | explicit_props | grasp_props | declared):
        prop = scene.objects.get(name)
        if prop and prop.type=="MESH":
            prop_names.append(name)
        elif name in explicit_props:
            raise ValueError("検査対象のメッシュがありません: "+name)
        else:
            audit.unknown.add("接触面を評価できるメッシュがありません: "+name)
    if not prop_names: audit.unknown.add("物体とのめり込み：対象指定なし")
    for name in list(prop_names):
        support=scene.objects[name].get("hm_stand")
        if not isinstance(support,str) or support in prop_names:continue
        if scene.objects.get(support) and scene.objects[support].type=="MESH":prop_names.append(support)
        else:audit.unknown.add("コップの台が見つかりません: "+support)
    inferred = 0
    slide_counts=Counter()
    anchor_source={}
    floor_speed=constraints.get("floor_velocity_m_s",[0.,0.])
    if (not isinstance(floor_speed,list) or len(floor_speed)!=2 or
            any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>100000 for v in floor_speed)):
        raise ValueError("floor_velocity_m_s はワールドXYの有限な速度2成分です")
    floor_step=Vector((*floor_speed,0.))/(metres*fps)
    required=Counter()
    missing=set(meta.get("unknown",[]))
    missing.update(reference_gaps)
    declared_items=constraints.get("held_items")
    linked=(held_items.HeldItems(r,scene.objects,carried,declared_items,missing)
            if carried or declared_items else None)
    if constraints.get("grip_slots"):
        try:held_items.checked_slot(r,scene.objects,constraints)
        except ValueError as exc:missing.add(str(exc))
    palm_ids={}
    if spring:
        from body_profile import skin_groups
        palm_ids={ob:skin_groups(r,ob) for ob,*_ in mesh_data}
        if "floor_z" not in constraints:missing.add("倒立中の基準床")
        if not interval and not any(a.get("hand_support") for a in frames.values()):
            missing.add("倒立中の支持区間")
    if fitted and not profile["ready"]:
        missing.add("体格の基準軸または四肢の情報が不足" if profile["missing_or_conflicting"] else "鉛直軸またはスケールの確認が必要")
    if fitted and profile["head_units"] is None:missing.add("頭部から靴までの外形が未測定")
    lifts=[lift_motion.Lift(spec,first,last,missing) for spec in lift_plan]
    tools=[object_grip.Grip(q,first,last,missing) for q in tool_plan]
    offsets={}
    if not frame_range:
        for cue in tools:
            if not first<=cue.spec['start']<=cue.spec['end']<=last:
                missing.add('保持区間の一部または全部が検査範囲外 '+cue.spec['object'])
    if tools and not meshes:missing.add("持ち手と道具の表面")
    grips=[grip_surface.Hold(q,r,first,last,scene,probes,missing) for q in grip_plan]
    clearances=[hand_clearance.Clearance(q,r,first,last,scene,probes,missing) for q in clearance_plan]
    returns=[arm_return.ArmReturn(spec,first,last,r,missing)
             for spec in arm_return.validate(constraints.get("arm_returns",[]))]
    missing.update("箱または台のメッシュがありません "+name for name in grasp_props-set(prop_names))
    missing.update(record_errors)
    if meta.get("recipe") and not frames:missing.add("動作の判定用フレームがありません")
    missing.update("接触対象がありません "+name for name in declared-set(prop_names))
    if meta.get("box_grips") and not holds:missing.add("箱の握りに必要な接触区間がありません")
    missing.update(hand_missing)
    correction=meta.get("reference_surface") or {}
    if (ad and ad.action and ad.action.get("hm_studio_stride")) or any(t.get("studio_stride") for t in frames.values()):
        from surface import stride_surface_ready
        if not (meshes and frames and all(t.get("studio_stride") for t in frames.values())
                and stride_surface_ready(r,ad.action if ad else None,correction.get("thighs"))):
            missing.add("左右の腿の補正を表示・レンダーの両方で確認できません")
    if correction.get("status") in ("corrective_table_budget","topology_changed"):
        missing.add("変形の補正テーブルが未適用 "+correction["status"])
    cups=surface_probe.cup_frames(frames)
    saved_cups=ad.action.get("hm_cup_spec") if ad and ad.action else None
    if saved_cups is not None:
        import json
        try:
            saved_holds=json.loads(saved_cups)
        except (ValueError,TypeError):
            saved_holds=None
        if not saved_holds or saved_holds!=cups:
            missing.add("保存されたカップの5指の保持区間とActionの記録が一致しません")
    elif cups:
        missing.add("カップの5指の保持区間を照合する記録がありません")
    for targets in cups.values():
        for cup in targets.values():
            if cup not in prop_names or scene.objects[cup].get("hm_stand") not in prop_names:
                missing.add("5指の把持を確認するカップまたは台がありません "+cup)
    lap={k:x["lap_support"] for k,x in frames.items() if x.get("lap_support")}
    specified_lap=any(x.get("lap_support") for x in constraints.get("frames",{}).values())
    openings=[finger_opening.Opening(row,r,probes,first,last,missing) for row in opening_specs]
    transits=[offer_check.Transit(row,first,last,missing)
              for row in offer_check.validate_transits(constraints.get("hand_transits",[]))]
    waits=offer_check.plan(meta,ad.action if ad else None,constraints.get("offer_holds",[]),first,last,missing)
    # Older actions without contact metadata contain the sequence and masks only.
    # Inspect those too, even if the new independent record is unavailable.
    saved_turn=ad.action.get("hm_turn_spec") if ad and ad.action else None
    turning=saved_turn is not None or (len(sequence)==1 and sequence[0].get("motion")=="turn"
             and sequence[0].get("contact","auto")=="auto"
             and sequence[0].get("movement_reference","auto")=="auto"
             and r.obj.get("hm_bundled_actor") and r.obj.get("white_figure"))
    if turning:
        frames=frames.copy()
        if saved_turn is not None:
            import json
            try:declared_support=json.loads(saved_turn)
            except (TypeError,ValueError):declared_support=None
            if (not isinstance(declared_support,dict) or not declared_support or
                    declared_support!={k:v.get("contacts") for k,v in frames.items()}):
                missing.add("振り返りの支持足が保存した踏み替えと一致しません")
        for at in range(first,last+1):
            k=str(at)
            row=frames.get(k,{})
            marker=row.get("contacts")
            if not isinstance(marker,list) or any(not isinstance(s,str) or s not in SIDES for s in marker) or len(marker)!=len(set(marker)):
                missing.add("振り返りの支持足の指定が不明です F"+k)
                frames[k]={**row,"contacts":[]}
            supplied=constraints.get("frames",{}).get(k,{})
            if "contacts" in supplied and set(supplied["contacts"])!=set(frames[k]["contacts"]):
                missing.add("振り返りの支持足の指定が検査設定で変わっています F"+k)
    action=ad.action if ad else None
    run_spec=action.get("hm_run_spec") if action else None
    walk_spec=action.get("hm_walk_spec") if action else None
    single=sequence[0] if len(sequence)==1 else {}
    shared=(single.get("contact","auto")=="auto" and single.get("movement_reference","auto")=="auto"
            and r.obj.get("hm_bundled_actor") and r.obj.get("white_figure"))
    walking=bool(walk_spec is not None or any(v.get("walk_roll") for v in frames.values())
                 or shared and single.get("motion")=="walk" and meta.get("rolling_support"))
    running=bool(run_spec is not None or any(v.get("sole_roll") for v in frames.values())
                 or shared and single.get("motion")=="run")
    if walking and running:missing.add("歩行と走行の支持記録が混在しています")
    explicit_patches=constraints.get("check_sole_patches",False) and (not fitted or last>first)
    patches=surface_probe.SoleTrack(floor_base,metres) if running or walking or explicit_patches else None
    if any(floor_speed) and (patches or rolling):
        raise ValueError("移動床と固定床の足裏追跡は併用できません")
    patch_expected=set()
    if patches and not surface_floor_known:
        missing.add("足裏の移動を測る水平な床の高さ floor_z が未指定")
    if running or walking:
        import json
        motion_label="歩行" if walking else "走行"
        roll_key,saved_spec=("walk_roll",walk_spec) if walking else ("sole_roll",run_spec)
        if saved_spec is not None and single.get("motion")!=("walk" if walking else "run"):
            missing.add("支持記録と動作が一致しません")
        if any(v.get(roll_key) for v in frames.values()) and saved_spec is None:
            missing.add(motion_label+"の支持足を照合する記録がありません")
        if saved_spec is not None:
            if not frames or not all(v.get(roll_key) for v in frames.values()):
                missing.add("足裏の回転を使った"+motion_label+"の記録が不足")
            try:saved_masks=json.loads(saved_spec)
            except (ValueError,TypeError):saved_masks=None
            if not saved_masks or saved_masks!={k:v.get("contacts") for k,v in frames.items()}:
                missing.add(motion_label+"の支持足が保存した記録と一致しません")
            if not meta.get("rolling_support") or set(rolling)!=set(SIDES):
                missing.add(motion_label+"の足裏の回転を比較する形状が不足")
        frames=frames.copy()
        for at in range(first,last+1):
            k=str(at)
            row=frames.get(k,{})
            mask=row.get("contacts")
            if not isinstance(mask,list) or any(s not in SIDES for s in mask) or len(set(mask))!=len(mask):
                missing.add(motion_label+"の支持足の指定が不明です F"+k)
                frames[k]={**row,"contacts":[]}
            assigned=constraints.get("frames",{}).get(k,{})
            if "contacts" in assigned and set(assigned["contacts"])!=set(frames[k]["contacts"]):
                missing.add(motion_label+"の支持足の指定が検査設定で変わっています F"+k)
    risk=bool(returns or openings or patches or turning or waits or pinch.active or fist.active or prop_names or meta.get("contact_plan") or lap or specified_lap or any(x.get("planes") for x in frames.values()))
    objects=[r.obj,*[scene.objects[n] for n in prop_names],*[o for o,*_ in mesh_data]]
    if meshes:
        from surface import reference_modifiers
        for mod in reference_modifiers(r):
            if mod.show_viewport:
                for node in mod.node_group.nodes:
                    if node.type=="OBJECT_INFO" and node.inputs["Object"].default_value is not None:
                        objects.append(node.inputs["Object"].default_value)
    if openings or returns or clearances or grips:divisions=max(2,divisions)
    sample_rate=240 if patches or sections and sections.auto else 120 if risk else 0
    times,divisions=integrity.timeline(first,last,divisions,fps,max(sample_rate,constraints.get("sample_hz",0)),objects)
    if comparison_times is not None:
        # Keep authored subframe instants even if a candidate replaces their keys.
        if comparison_times:
            times = integrity.merge_samples(set(times).union(comparison_times),divisions)
        else:
            comparison_times.extend(times)
    bracing=any(c.get("role","").startswith("shin.") for c in meta.get("contact_plan",[])) or any(
        c.get("role","").startswith("shin.") for x in frames.values() for c in x.get("planes",{}).values())
    transfer_start=None
    segmented=bool(r.obj.get("white_figure") and meshes)
    try:
        for rest in rests:rest.prime(first,scene,metres,missing)
        for index,f in enumerate(times):
            audit.sample_index=index
            rate=fps/(f-times[index-1]) if index else fps*divisions
            accel_rate=2*fps/(f-times[index-2]) if index>1 else rate
            scene.frame_set(math.floor(f),subframe=f-math.floor(f))
            graph = bpy.context.evaluated_depsgraph_get()
            ob = r.obj.evaluated_get(graph)
            world = ob.matrix_world
            local_scale = sum(world.to_scale())/3
            p = evaluated_pose(r,ob)
            if audit.segments:audit.segments.at(ob)
            for lift in lifts:lift.sample(f,scene,graph,p,world,r,metres,missing)
            for cue in returns:cue.sample(f,p,world,metres,fps,missing)
            for trip in transits:trip.sample(audit,f,p,world,metres,fps,required,missing)
            for wait in waits:wait.sample(audit,f,p,world,metres,required,missing)
            for side, summary in hand_phrasing.items():
                bones = ob.pose.bones
                position = (bones[r.names["hand."+side]].head-bones[r.names["hips"]].head)/r.height
                if side in previous_hand:
                    distance = (position-previous_hand[side]).length
                    speed = distance*rate
                    summary["transitions"] += 1
                    summary["path_heights"] += distance
                    if speed > max(1e-5,summary["peak_speed_heights_s"]):
                        summary.update(peak_speed_heights_s=speed,peak_frame=f)
                previous_hand[side] = position
            frame=sample_metadata(frames,constraints.get("frames",{}),f)
            if turning or walking:
                required["support_gap"]+=1
                audit.record("support_gap",f,"hips",int(not set(frame.get("contacts",()))&set(SIDES)),0,"gap")
            pressing=pinch.at(f,frame,missing)
            closed=fist.at(f,frame,missing)
            if pressing&closed:missing.add("同じ手でつまみと握り拳を同時に指定しています")
            pads=defaultdict(list)
            for metric in ("pinch_gap","pinch_surface","pinch_cross"):
                if pressing:required[metric]+=len(pressing)
            cup_at={s:name for s,name in cups.get(str(math.floor(f)),{}).items()
                    if cups.get(str(math.ceil(f)),{}).get(s)==name}
            for s,name in cup_at.items():
                required["cup_digit"]+=len(DIGITS)
                if frame.get("targets",{}).get(s,{}).get("grasp_object")!=name:
                    missing.add("検査した時刻にカップの保持対象がありません "+name)
            integrity.contracts(meta,f,frame,missing)
            facial.measure(audit,required,missing,r,p,graph,frame,f)
            event=frame.get("event")
            item=sequence[event] if isinstance(event,int) and 0<=event<len(sequence) else {}
            # Older actions did not store event indices. Use only an unambiguous seat.
            seat=item.get("object") if frame.get("motion") in ("sit","rise") else None
            if constraints.get("seat"):seat=constraints["seat"]
            if not seat and frame.get("motion") in ("sit","rise") and len(seat_names)==1:seat=next(iter(seat_names))
            patch=None
            if seat in prop_names:
                patch=surface_probe.support_patch(scene.objects[seat].evaluated_get(graph))
                if not patch:audit.unknown.add("平らな座面を同定できません: "+seat)
            if seat:
                required["seat_depth"]+=1
                if not patch:missing.add("座面の平面を特定できません")
            if frame.get("contacts"):
                required["sole_gap"]+=len(set(frame["contacts"]))
            for s,goal in frame.get("targets",{}).items():
                for key in ("palm","finger","bearing"):
                    if key in goal:required[key]+=1
                if goal.get("finger"):required["finger_surface"]+=1
            for side in frame.get("elbow_guides",{}):required["elbow_guide"]+=1
            if frame.get("motion") in ("walk","run","turn"):initial_stand=None
            if frame.get("motion")=="stand" and f==int(f):
                nxt=frames.get(str(f+1),{})
                if nxt.get("motion")!="stand" or nxt.get("event")!=event:
                    anchor=(world @ p.point("hips"))*metres
                    if initial_stand is not None:
                        audit.record("stance_drift",f,"hips",(anchor-initial_stand).length,.002,"m")
                    else:initial_stand=anchor
            for side in hand_phrasing:
                position=p.point("hand."+side)-p.point("hips")
                if side in last_wrist and frame.get("motion")=="stand" and item.get("speed",1)<=1.1:
                    # Acting diagnostic for ordinary returns; not a medical velocity limit.
                    audit.record("return_snap",f,"hand."+side,(position-last_wrist[side]).length*rate/r.height,1.65,"height/s")
                last_wrist[side]=position
            audit.style = style*frame.get("style",1)
            audit.joints(f,p,frame,world)
            if profile:check_lengths(audit,profile,world,f,p,metres)
            if audit.character_limits and "head" in r.names and "chest" in r.names:
                for k,v in head_angles(r,p).items():audit.custom_limit(f,"head",k,v)
            audit.overlaps(f,p,metres*local_scale)
            for role,name in r.names.items():
                q = p.parent_delta(role).inverted() @ p.delta(role)
                if direct_fk:
                    pb=ob.pose.bones[name]
                    if pb.rotation_mode=="QUATERNION" and pb.bone.use_inherit_rotation:
                        basis=r.rot[name]
                        local=basis @ pb.rotation_quaternion.normalized() @ basis.inverted()
                        if min((q-local).magnitude,(q+local).magnitude)<2e-6:q=local
                if f==first: first_rot[role]=q.copy()
                if f==last and constraints.get("loop"):
                    dist = 2*math.degrees(math.acos(clamp(abs(first_rot[role].dot(q)),0,1)))
                    audit.record("loop_pose",f,role,dist,5*style,"deg")
                if role in previous:
                    delta = q @ previous[role].inverted()
                    if delta.w<0: delta.negate()
                    axis=Vector((delta.x,delta.y,delta.z))
                    rad=2*math.atan2(axis.length,delta.w)
                    v=axis*(math.degrees(rad)*rate/max(axis.length,1e-12))
                    audit.record("rotation_jump",f,role,v.length,800*style,"deg/s")
                    if role in velocities:
                        audit.record("acceleration",f,role,(v-velocities[role]).length*accel_rate,22000*style,"deg/s²")
                    velocities[role] = v
                previous[role] = q
            support = []
            measured_floor=(patches.heights(mesh_data,probes,graph)
                            if patches and surface_floor_known and ("contacts" not in frame or fitted) else {})
            for s in SIDES:
                foot = "foot."+s
                toe = "toe."+s if "toe."+s in r.names else foot
                if foot not in r.names: continue
                toe_point = world @ p.point(toe)
                floor = constraints.get("floor_z",0.0)
                # Height of this rest marker above the sole in armature space.
                rest_height = max(0,(world.to_3x3() @ r.point(toe)).z)
                height = toe_point.z-rest_height-floor
                if fitted and s in measured_floor:height=measured_floor[s]
                if "contacts" in frame:
                    contact = s in frame["contacts"]
                elif s in measured_floor:
                    height=measured_floor[s]
                    contact=abs(height)*metres<=.002
                    inferred+=1
                else:
                    contact = abs(height)<.018*r.height*local_scale
                    inferred += 1
                if not contact:
                    anchors.pop(s,None)
                    continue
                # For a rolling rigid foot the anatomical toe moves. Compare
                # the measured motion to the no-slip arc of the actual sole.
                marker = world @ rolling[s].measured(p,s) if s in rolling else toe_point
                if s in rolling:
                    height = marker.z-floor
                point=marker-floor_step*(f-first)
                contact_source="explicit" if "contacts" in frame else "inferred"
                if anchor_source.get(s)!=contact_source:
                    anchors.pop(s,None)
                    anchor_source[s]=contact_source
                error=point-anchors.setdefault(s,point.copy())
                slide_counts[contact_source]+=1
                tolerance=min(.005,.012*r.height*local_scale*metres)
                if fitted and profile.get("ready"):
                    tolerance=min(tolerance,profile["fit"]["support_tolerance_mm"]*.001)
                if not fitted or last>first:
                    audit.record("foot_slide",f,foot,error.xy.length*metres,tolerance,"m",
                                 anchor=list(toe_point-error),landmark=toe,contact_source=contact_source)
                audit.record("ground",f,foot,abs(height)*metres,.025*r.height*local_scale*metres,"m",offset_z=-height)
                heel = world @ p.point(foot)
                width=.027*r.height
                if fitted and profile["ready"] and profile["sides"][s].get("shoe_width_m"):
                    width=.5*profile["sides"][s]["shoe_width_m"]/profile["m_per_local_up"]
                half_width = world.to_3x3() @ (p.delta(foot) @ r.left*width)
                support.extend((heel-half_width,heel+half_width,toe_point-half_width,toe_point+half_width))
            supported_soles=[]
            if arm_path is not None:
                arm_path.append((f,[(world @ p.point(k))*metres for k in
                    ("hips","upper_arm.L","forearm.L","hand.L","upper_arm.R","forearm.R","hand.R")],
                    [p.delta(k) for k in ("forearm.L","hand.L","forearm.R","hand.R")]))
            if shift is not None and f in (shift.get("start"),shift.get("middle")):
                landmarks[f]=[(world @ p.point(k))*metres for k in ("hips","foot.L","foot.R")]
            com = measure_com(r,p,profile,markers)
            if com is not None:
                com = world @ com
                if shift is not None and f in (shift.get("start"),shift.get("middle")):
                    # In a two-foot stance measure the requested *direction*, not forces.
                    # Measure relative to the ankle midpoint, removing object translation.
                    left,right=(world @ p.point("foot."+s) for s in ("L","R"))
                    axis=left-right
                    axis.z=0
                    if axis.length>1e-7:
                        offset=(com-(left+right)*.5).dot(axis.normalized())*metres*1000.
                        if shift["side"]=="R":offset=-offset
                        shift["observed_offsets_mm"][str(f)]=round(offset,5)
                        if f==shift["start"]:shift_base=offset
                        elif shift_base is not None:
                            delta=offset-shift_base
                            shift.update(samples=1,toward_mm=round(delta,5))
                            audit.record("stance_shift",f,"hips",max(.1-delta,0.),0.,"mm",
                                         component=shift["side"],toward_mm=round(delta,5))
                if last_com is not None:
                    velocity = (com-last_com)*rate*metres
                    kinetics["peak_com_speed_m_s"] = max(kinetics["peak_com_speed_m_s"],velocity.length)
                    kinetics["measured_transitions"] += 1
                    if last_velocity is not None:
                        kinetics["peak_com_acceleration_m_s2"] = max(kinetics["peak_com_acceleration_m_s2"],(velocity-last_velocity).length*accel_rate)
                    last_velocity = velocity
                if support and not frame.get("dynamic",False) and last_com is not None and (com-last_com).length*rate<.14*r.height*local_scale:
                    supported_soles=list(support)
                last_com = com
            surfaces={}
            parts={}
            for cue in openings:cue.begin(ob)
            digit_parts={}
            grasp_points={}
            sole_points={}
            if patches:patch_parts=defaultdict(list)
            planted=frame.get("hand_support",{})
            if interval and interval[0]-1e-6<=f<=interval[1]+1e-6:
                planted={s:floor_base for s in SIDES}
            palm_low={}
            lowest=None
            hand_low={}
            contact_clouds=defaultdict(list)
            contacting={v["role"] for v in frame.get("planes",{}).values()}
            lap_cues=frame.get("lap_support",{})
            contacting.update("hand."+s for s in lap_cues)
            box_hands=box_grip.paired(frame.get("planes",{}))
            if not box_hands:skin_anchors.clear()
            if not box_hands and any(c.get("grasp") for c in frame.get("planes",{}).values()):
                missing.add("箱を持つ左右の固定区間を確認できません")
            box_parts=defaultdict(lambda:defaultdict(list))
            for obj,count,edges,base in mesh_data:
                mesh = obj.evaluated_get(graph).data
                if len(mesh.vertices)!=count or not references[obj].matches(mesh):
                    missing.add("メッシュ："+obj.name+" のトポロジー変化")
                    continue
                pts = np.empty(count*3,dtype=np.float32)
                mesh.vertices.foreach_get("co",pts)
                pts = pts.reshape(-1,3)
                if not np.isfinite(pts).all():
                    missing.add("メッシュ："+obj.name+" の変形後の座標が不正です")
                    continue
                pool=probes.get(obj.name,{})
                matrix=obj.evaluated_get(graph).matrix_world
                if contour is not None and obj==contour.obj:
                    contour.sample(pts,matrix,p,world,f)
                if spring and not obj.hide_render:
                    z=pts @ np.array(matrix[2][:3])+matrix[2][3]
                    low=float(z.min())
                    if lowest is None or lowest[0]>low:lowest=(low,obj.name)
                    for side in planted:
                        ids=palm_ids[obj].get("hand."+side)
                        if ids is not None:palm_low[side]=min(palm_low.get(side,math.inf),float(z[ids].min()))
                for cue in openings:cue.collect(obj,pts,matrix,p,world,f)
                if check_digits:digit_surface.collect(digit_parts,obj,mesh,pts,matrix,tags[obj],raw_digits,missing)
                for s in sorted(pressing|closed):
                    for d in (DIGITS if s in closed else ("thumb","index")):
                        key=d+"3."+s
                        faces=pool.get(key+"_faces")
                        if faces:
                            vertices=surface_probe.transform(matrix,pts[pool[key]])
                            # Only use vertices belonging to an actual distal face.
                            ids,local=np.unique(faces,return_inverse=True)
                            pads[key].append(surface_probe.Patch(vertices[ids],local.reshape(-1,3)))
                for limb in contacting:
                    zone=limb.replace("foot.","sole.").replace("shin.","knee.")
                    if zone in pool:contact_clouds[limb].append(surface_probe.transform(matrix,pts[pool[zone]]))
                    if limb.startswith("hand."):
                        for region in box_grip.ZONES:
                            ids=pool.get(region+"."+limb[-1])
                            if ids is not None:box_parts[limb][region].append(surface_probe.transform(matrix,pts[ids]))
                if obj not in plain_heads:
                    surface_probe.add_surfaces(parts,pool,matrix,pts)
                for s in SIDES:
                    if frame.get("targets",{}).get(s,{}).get("grasp_object"):
                        zones=(*DIGITS,"digits") if s in cup_at else ("thumb","digits")
                        for region in zones:
                            key=region+"."+s
                            if key in pool:
                                grasp_points.setdefault(key,[]).append(surface_probe.transform(matrix,pts[pool[key]]))
                    palm="hand."+s
                    if s in planted and palm in pool:
                        bottom=float(surface_probe.transform(matrix,pts[pool[palm]])[:,2].min())
                        hand_low[s]=min(hand_low.get(s,float("inf")),bottom)
                    sole="sole."+s
                    if sole in pool:
                        shoe=surface_probe.transform(matrix,pts[pool[sole]])
                        if patches and not obj.hide_render:
                            patch_parts[s].append((obj.name,pool[sole],shoe))
                        low=float(shoe[:,2].min())-floor_base
                        if supported_soles and s in anchors:
                            sole_points.setdefault(s,[]).append(shoe)
                        surfaces[sole]=min(surfaces.get(sole,float("inf")),low)
                    goal=frame.get("targets",{}).get(s,{}).get("finger")
                    if goal and "tip."+s in pool and "index1."+s in r.names:
                        ids=pool["tip."+s]
                        cap=surface_probe.transform(matrix,pts[ids])
                        err=surface_probe.shaft_error(cap,world@p.point("index1."+s),goal)
                        if err is not None:
                            audit.record("finger_surface",f,"hand."+s,err,10.*audit.style,"deg",vertices=ids.tolist(),mesh=obj.name)
                            surfaces["tip."+s]=err
                if patch and "seat" in pool:
                    gap=surface_probe.seat_distance(surface_probe.transform(matrix,pts[pool["seat"]]),patch,pool.get("seat_faces"))
                    if gap is not None: surfaces["seat"]=min(surfaces.get("seat",float("inf")),gap)
                if sections and sections.mesh == obj:
                    sections.observe(ob,matrix,pts,metres,f,audit)
                mesh_strain.record(audit,references[obj],graph,matrix,pts,edges,base,metres,
                                   style,f,obj.name,missing,strain_check,index=index)
            if spring and lowest is not None:
                audit.record("fit_floor",f,lowest[1],max(0.,floor_base-lowest[0])*metres,.001,"m")
            for s in SIDES:
                if s not in planted:
                    wrist_anchors.pop(s,None)
                    continue
                palm="hand."+s
                required["hand_support_height"]+=1
                required["hand_support_drift"]+=1
                tolerance=profile["fit"]["palm_tolerance_mm"]*.001 if fitted and profile["ready"] else .006
                if spring:
                    required["palm_patch"]+=1
                    if s in palm_low:
                        audit.record("palm_patch",f,palm,abs(palm_low[s]-planted[s])*metres,tolerance,"m")
                if s in hand_low:
                    gap=(hand_low[s]-planted[s])*metres
                    audit.record("hand_support_height",f,palm,abs(gap),tolerance,"m",signed_gap_m=gap)
                if palm in r.names:
                    point=(world@p.point(palm)).xy
                    delta=point-wrist_anchors.setdefault(s,point.copy())
                    audit.record("hand_support_drift",f,palm,delta.length*metres,.01,"m")
            for role,goal in frame.get("trajectory",{}).items():
                required["trajectory"]+=1
                if role in r.names:
                    err=(world@p.point(role)-Vector(goal["world"])).length*metres
                    audit.record("trajectory",f,role,err,goal["mm"]*.001,"m",target=goal["world"])
            if meta.get("box_grips") and len(box_hands)==2 and not holds:
                missing.add("箱の保持区間が不足")
            for s in sorted(closed):
                surface_probe.fist_readings(audit,f,s,pads,digit_parts,r.height*local_scale,metres,required,missing)
            for s in sorted(pressing):
                surface_probe.pinch_readings(audit,f,s,pads,metres,missing)
            for cue in grips:cue.sample(f,scene,graph,metres*1000,audit,required,missing)
            for cue in clearances:cue.sample(f,scene,graph,metres*1000,audit,required,missing)
            for cue in openings:cue.measure(audit,f,metres,required,missing)
            if check_digits:
                digit_surface.check(audit,f,digit_parts,required,missing,raw_digits)
                digit_surface.check_folds(audit,f,digit_parts,required,missing,p,raw_digits)
            if lap_cues:
                integrity.lap_gap(audit,f,lap_cues,parts,box_parts,metres,required,missing)
            # Collapsed props have no valid local coordinates. Keep checking other
            # objects and the remaining samples, and report the gap in coverage.
            inverses={}
            for name in prop_names:
                try:
                    inv=scene.objects[name].evaluated_get(graph).matrix_world.inverted()
                    if not np.isfinite(np.asarray(inv)).all():raise ValueError
                except ValueError:
                    missing.add("対象物の座標を逆変換できません "+name)
                else:inverses[name]=inv
            solids=solid_contact.measure(pairs,audit,f,scene,graph,metres,required,missing)
            for rest in rests:rest.sample(f,solids,audit,required,missing)
            integrity.support(audit,f,scene,graph,holds,box_hands,prop_names,metres,required,missing)
            for limb,cue in box_hands.items():
                obj=scene.objects.get(cue["object"])
                ev=obj.evaluated_get(graph) if obj and obj.type=="MESH" else None
                if not cue.get("grasp") and not box_grip.side_face(cue,ev):continue
                for metric in ("box_palm","box_thumb","box_fingers"):required[metric]+=1
                if cue.get("grasp"):
                    required["box_thumb_top"]+=1
                    required["finger_coupling"]+=4
                distances=box_grip.probe(cue,ev,box_parts[limb],metres) if ev else None
                if distances is None:
                    missing.add("箱の形状または手のひらと5本の指の測定が不足 "+limb)
                    continue
                if cue.get("grasp"):
                    integrity.skin_drift(audit,f,limb,ev,box_parts[limb],metres,skin_anchors,required,missing)
                    integrity.palm_patch(audit,f,limb,ev,parts.get("palm."+limb[-1],[]),metres,required)
                worst=max(box_grip.FINGERS,key=distances.get)
                checks=[("box_palm","palm"),("box_thumb","thumb"),("box_fingers",worst)]
                if cue.get("grasp"):checks.append(("box_thumb_top","thumb_top"))
                for metric,zone in checks:
                    audit.record(metric,f,limb,distances[zone],min(cue["mm"],3.),"mm",component=zone,
                                 object=cue["object"],gaps_mm={k:round(v,4) for k,v in distances.items()})
            for ident,c in frame.get("planes",{}).items():
                required["surface_distance"]+=1
                if c["lock"]:required["surface_drift"]+=1
                role=c["role"]
                normal=Vector(c["normal"]).normalized()
                center=Vector(c["center"])
                point=Vector(c["world"])
                obj=scene.objects.get(c["object"]) if c["object"] else None
                if c["object"] and (not obj or obj.type!="MESH"):
                    missing.add("接触物がありません "+c["object"])
                    continue
                if obj:
                    if obj.name not in inverses:continue
                    actual=obj.evaluated_get(graph).matrix_world.translation
                    point+=actual-center
                    center=actual
                if role.startswith("hand.") and role not in box_hands:
                    integrity.pressure(audit,f,role,c,frame.get("targets",{}).get(role[-1],{}),box_parts[role],
                                       obj.evaluated_get(graph) if obj else None,normal,point,metres,required,missing)
                if c["lock"] and role in r.names:
                    rel=world@p.point(role)-center
                    offset=rel-surface_anchors.setdefault(ident,rel.copy())
                    audit.record("surface_drift",f,role,project(offset,normal).length*metres,.01,"m",component=ident)
                if contact_clouds[role]:
                    cloud=np.concatenate(contact_clouds[role])
                    if obj:
                        ev=obj.evaluated_get(graph)
                        local=surface_probe.transform(inverses[obj.name],cloud)
                        limits=np.array(ev.bound_box)
                        axis=np.abs(np.array(ev.matrix_world.to_3x3().transposed()@normal)).argmax()
                        dims=[j for j in range(3) if j!=axis]
                        inside=np.all((local[:,dims]>=limits.min(0)[dims]-.0001)&(local[:,dims]<=limits.max(0)[dims]+.0001),axis=1)
                        cloud=cloud[inside]
                    if len(cloud):
                        gap=float(((cloud-np.array(point))@np.array(normal)).min())*metres
                        audit.record("surface_distance",f,role,abs(gap),c["mm"]*.001,"m",component=ident,
                                     signed_gap_m=gap,object=c["object"])
                    else:missing.add("接触対象の面外 "+role)
            for head in plain_heads:
                face=surface_probe.object_surface(head.evaluated_get(graph))
                if face:parts.setdefault("head",[]).append(face)
            integrity.lower_body(audit,f,parts,metres,floor_base,surface_floor_known,required,missing,segmented)
            if com is not None and bracing:
                active=[s for s in SIDES if surfaces.get("sole."+s,1.)*metres<.002]
                if len(active)==1 and not frame.get("planes"):
                    if transfer_start is None:transfer_start=f
                    if f-transfer_start>=.25*fps:
                        center=world@p.point("foot."+active[0])
                        distance=abs((com-center).dot((world.to_3x3()@r.left).normalized()))*metres
                        audit.record("weight_transfer",f,"hips",distance,.060*r.height*local_scale*metres,"m",support=active[0])
                else:transfer_start=None
            if fitted and meshes:check_surfaces(audit,f,parts,required,missing)
            if linked and linked.data["active"]:
                linked.sample(graph,r.obj.evaluated_get(graph),parts,metres,constraints.get("floor_z"),f,audit,missing)
            if rolling_head:
                required["head_gap"]+=1
                if meshes and parts.get("head") and parts.get("torso"):
                    n=surface_probe.count_pairs(parts,"head","torso")
                    head_joint["min_pairs"]=min(n,head_joint["min_pairs"]) if head_joint["samples"] else n
                    head_joint["max_pairs"]=max(n,head_joint["max_pairs"])
                    head_joint["samples"]+=1
                    audit.record("head_gap",f,"head",int(n==0),0,"gap",component="torso")
                else:missing.add("独立した頭と胴の接続面")
            if shoulder_parts:
                for side,entry in attachment.items():
                    arm="arm."+side
                    required["shoulder_gap"]+=1
                    if not meshes or not parts.get(arm) or not parts.get("torso"):
                        missing.add("独立した肩の接続面 "+side)
                        continue
                    from shoulder_contour import sleeve_attachment
                    n=sleeve_attachment(r,p,world,parts,side,metres,entry,f)
                    entry["min_pairs"]=n if not entry["samples"] else min(entry["min_pairs"],n)
                    entry["max_pairs"]=max(entry["max_pairs"],n)
                    entry["samples"]+=1
                    audit.record("shoulder_gap",f,arm,int(n==0),0,"gap",component="torso")
            for a,b in (("hand.L","arm.R"),("hand.R","arm.L"),("forearm.L","forearm.R"),
                        ("hand.L","head"),("hand.R","head"),("hand.L","hand.R"),
                        ("hand.L","torso"),("hand.R","torso"),("forearm.L","torso"),("forearm.R","torso")):
                if a in parts and b in parts:
                    audit.record("limb_surface",f,a,surface_probe.count_pairs(parts,a,b),0,"triangle_pairs",component=b)
                elif meshes and ((frame.get("motion")=="cross" and b!="head") or
                                 (frame.get("motion") in ("think","head_hold","confused") and b=="head") or
                                 (frame.get("motion") in ("laugh","angry","surprise","confused","nod") and b=="torso")):
                    missing.add("交差を測る面が不足 "+a+" / "+b)
            if patches:
                mask=frame.get("contacts",())
                patch_expected.update(mask)
                for s in SIDES:
                    patches.sample(audit,f,s,patch_parts[s],s in mask,missing)
            if supported_soles:
                # A bound ankle is not the back of a heel. Use the contact part of
                # each supporting shoe for quasi-static motions, never a flying foot.
                footprint=[]
                if set(sole_points)==set(anchors):
                    for pieces in sole_points.values():
                        xyz=np.concatenate(pieces)
                        footprint.extend(Vector(v) for v in xyz[xyz[:,2]<=xyz[:,2].min()+.008/metres])
                actual=footprint if len(footprint)>=3 else supported_soles
                audit.record("balance",f,"hips",support_error(com,actual)*metres,profile["fit"]["balance_tolerance_m"] if fitted and profile["ready"] else .018*r.height*local_scale*metres,"m",
                             correction=list((sum(actual,ZERO.copy())/len(actual)-com).xy),
                             support_source="sole" if actual is footprint else "bones")
            if surfaces:evidence.append({"frame":f,**{k:round(v if k.startswith("tip.") else v*metres,6) for k,v in surfaces.items()}})
            for s in SIDES:
                key="sole."+s
                if key in surfaces:
                    gap=surfaces[key]
                    audit.record("sole_depth",f,"foot."+s,max(0.,-gap)*metres,.002,"m",offset_z=-gap)
                    if s in frame.get("contacts",[]):
                        audit.record("sole_gap",f,"foot."+s,max(0.,gap)*metres,.006,"m",offset_z=-gap)
                elif meshes and s in frame.get("contacts",[]):
                    audit.unknown.add(s+"の靴底を同定できません")
                    missing.add(s+"の接地面")
                if frame.get("targets",{}).get(s,{}).get("finger") and "tip."+s not in surfaces:
                    audit.unknown.add(s+"の人差し指の表面を測定できません")
                    missing.add(s+"の人差し指表面")
            if "seat" in surfaces:
                gap=surfaces["seat"]
                audit.record("seat_depth",f,"hips",max(0.,-gap)*metres,.002,"m",offset_z=-gap,object=seat)
                if ((frame.get("motion")=="sit" and frame.get("phase",0)>=.995) or
                    (frame.get("motion")=="rise" and frame.get("phase",1)<=.005)):
                    audit.record("seat_gap",f,"hips",max(0.,gap)*metres,.008,"m",offset_z=-gap,object=seat)
            elif patch and meshes:
                if any("seat" in pool for pool in probes.values()):
                    # Outside the finite footprint there is no intrusion, but
                    # a required seated endpoint cannot be certified.
                    audit.record("seat_depth",f,"hips",0.,.002,"m",object=seat)
                if ((frame.get("motion")=="sit" and frame.get("phase")==1.) or
                    (frame.get("motion")=="rise" and frame.get("phase")==0.)):
                    missing.add("着座終端が座面の投影外です")
            touched={}
            for name in prop_names:
                if name not in inverses:continue
                prop = scene.objects[name].evaluated_get(graph)
                shape=surface_probe.object_surface(prop) if meshes else None
                if tools:
                    touched[name]=shape
                    if prop.hide_render or prop.hide_viewport or not shape:
                        missing.add("持ち物または支持物が非表示か測定不能 "+name)
                    for tool in tools:
                        tool.sample(f,prop,shape,digit_parts,tags if check_digits else {},metres*1000,audit,required,missing)
                tree = BVHTree.FromObject(prop,graph)
                corners=prop.bound_box
                bounds=tuple(Vector([op(v[i] for v in corners) for i in range(3)]) for op in (min,max))
                for part,groups in parts.items():
                    if part.startswith(("arm.","thigh.","lower.")) or part in ("head","torso"):
                        required["limb_prop"]+=1
                        if shape:
                            audit.record("limb_prop",f,part,sum(s.intersections(shape) for s in groups),0,
                                         "triangle_pairs",component=name,object=name)
                for s in SIDES:
                    hand="hand."+s
                    required["prop_surface"]+=1
                    if name in grasp_props:
                        required["box_arm"]+=1
                        forearm="forearm."+s
                        if shape and forearm in parts:
                            hits=sum(sample.intersections(shape) for sample in parts[forearm])
                            audit.record("box_arm",f,forearm,hits,0,"triangle_pairs",component=name,object=name)
                    if shape and hand in parts:
                        hits=sum(sample.intersections(shape) for sample in parts[hand])
                        audit.record("prop_surface",f,hand,hits,0,"triangle_pairs",component=name,object=name)
                    elif meshes and frame.get("targets",{}).get(s,{}).get("grasp_object")==name:
                        missing.add("手と対象物の交差を測る面が不足 "+hand+" / "+name)
                    if frame.get("targets",{}).get(s,{}).get("grasp_object")==name:
                        role = "hand."+s
                        if shape:
                            for group,gap in surface_probe.grasp_distances(grasp_points,s,shape):
                                required["grasp_clearance"]+=1
                                if gap is None:
                                    missing.add("把持を測る指の面が不足 "+group+"."+s)
                                else:
                                    audit.record("grasp_clearance",f,role,gap*metres,.0035,"m",component=group,object=name)
                        if cup_at.get(s)==name and shape:
                            for digit,gap in surface_probe.grasp_distances(grasp_points,s,shape,DIGITS):
                                if gap is None:
                                    missing.add("5指の把持を測る指の面が不足 "+digit+"."+s)
                                else:
                                    audit.record("cup_digit",f,role,gap*metres,.0035,"m",component=digit,object=name)
                        pad = cup_pad(r,s,frame.get("motion")=="pick")
                        point = world @ (p.point(role)+p.delta(role) @ pad)
                        hit,_,_,_ = tree.find_nearest(inverses[name] @ point)
                        if hit is not None:
                            delta = prop.matrix_world @ hit-point
                            audit.record("contact_gap",f,role,delta.length*metres,.009*r.height*local_scale*metres,"m",
                                         object=name,push=list(world.to_3x3().inverted() @ delta))
                    for role in ["hand."+s,*[f"{d}3.{s}" for d in DIGITS]]:
                        if role not in r.names: continue
                        v = p.point(role)
                        if "3." in role: v = v+p.delta(role) @ digit_vector(r,role.split("3.")[0],3,s)
                        pt = inverses[name] @ (world @ v)
                        hit,normal,_,_ = tree.find_nearest(pt)
                        if hit is None: continue
                        delta = prop.matrix_world.to_3x3() @ (hit-pt)
                        depth = delta.length*metres if inside_surface(tree,pt,bounds) else 0
                        audit.record("prop_overlap",f,role,depth,.004*r.height*local_scale*metres,"m",
                                     object=name,push=list(world.to_3x3().inverted() @ delta))
            if tools:
                object_grip.props(meta,tools,tool_pairs,touched,parts,offsets,f,metres*1000,audit,required,missing)
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    for cue in tools:
        q=cue.spec
        expected=sum(q['start']<=t<=q['end'] for t in times)
        if cue.data['samples']!=expected:
            missing.add("物体の保持時点が不足 "+q['object'])
    for cue in openings:cue.finish(missing)
    for cue in returns:cue.finish(audit,required,missing)
    for lift in lifts:lift.finish(audit,required,missing)
    for trip in transits:trip.finish(missing)
    for wait in waits:wait.finish(audit,fps,required,missing)
    if not audit.samples["palm"]: audit.unknown.add("手掌の目標誤差：評価区間または方向指定なし")
    if not audit.samples["finger"]: audit.unknown.add("指先の目標誤差：評価区間または方向指定なし")
    if not required.get("hand_support_height"):audit.unknown.add("手の支持面・滑り：支持区間と高さの指定なし")
    if inferred: audit.unknown.add("明示接地がないフレームは足裏高から推定。滑り・踏み替えの判定は要目視")
    if patches:patches.finish(explicit_patches,patch_expected,missing)
    if spring:required["fit_floor"]=len(times)
    if sections:
        for section in sections.sections.values():
            if section.count<len(times):
                audit.unknown.add(f"断面 {section.name} は {section.count}/{len(times)} 時点で測定")
        if sections.auto:
            required["section_outside"]=len(times)
    elif meshes and r.obj.get("hm_auto_rig"):
        missing.add("自動リグの胸部断面")
    if shift is not None:
        if len(landmarks)==2:
            from shoulder_fit import shift_landmarks
            shift["landmarks"]=shift_landmarks(landmarks[shift["start"]],landmarks[shift["middle"]],shift["side"])
        if not shift["samples"]:
            if not com_scope["usable"]:
                roles=sorted({k for group in com_scope["missing_roles"].values() for k in group})
                reason="推定重心の体節が不足（質量表の%.1f%%、必要%.1f%%） "%(
                        com_scope["covered_mass"]*100,MIN_COM_MASS*100)+"、".join(roles)
            elif not all(shift.get(t) in times for t in ("start","middle")):
                reason="両足支持の重心移動には開始と中間の姿勢が必要"
            else:reason="左右の足首を結ぶ水平軸を特定できません"
            shift["unmeasured_reason"]=reason
            missing.add(reason)
        required["stance_shift"]=1
    if linked and linked.data["active"]:
        for name,row in linked.data["items"].items():
            if row["samples"]!=len(times):missing.add("手持ち品の測定時点が不足 "+name)
    metrics = {}
    for code in RULES:
        if code in held_items.RULES and not (linked and linked.data["active"]):continue
        if code=="head_gap" and not rolling_head:continue
        if code=="shoulder_gap" and not shoulder_parts:continue
        if code=="stance_shift" and shift is None:continue
        if code in body_shape.RULES and not sections:continue
        if code=="wrist_rotation_bound" and not audit.samples[code]:continue
        if code in ("fit_floor","palm_patch") and not spring:continue
        if code in ("fit_surface","chain_stretch") and not fitted:continue
        if code=="character_limit" and not audit.character_limits:continue
        if code in grip_surface.RULES and not grips:continue
        if code in object_grip.RULES and not tools:continue
        if code in hand_clearance.RULES and not clearances:continue
        if code in arm_return.RULES and not required.get(code):continue
        if code in lift_motion.RULES and not lifts:continue
        if code=="box_penetration" and not pairs:continue
        if code in box_rest.RULES and not rests:continue
        if code=="sole_patch" and not patches:continue
        if code=="wrist_stall" and not transits:continue
        if code=="finger_opening" and not openings:continue
        if code=="digit_gain" and not any(cue.split for cue in openings):continue
        vals = audit.samples[code]
        metrics[code] = {"observations":len(vals),"flagged":audit.hits[code],"rate":audit.hits[code]/len(vals) if vals else None,
                         "max":round(max(vals),6) if vals else None,"mean":round(sum(vals)/len(vals),6) if vals else None}
    if audit.character_limits:
        expected=sum(1 if k.startswith("head_") else 2 for k in audit.character_limits)
        required["character_limit"]=len(times)*expected
    for key,count in required.items():
        if metrics[key]["observations"]<count:missing.add(key+" の必要な測定が不足")
    if not mesh_data:missing.add("変形後の表面")
    if shifted_cap and (not contour or any(d["samples"]!=len(times) for d in contour.data.values())):
        missing.add("肩の輪郭の測定不足")
    if not surface_floor_known and required["sole_gap"]:missing.add("接地する床の絶対位置")
    if audit.elbow_skipped:missing.add("肘ガイドの未評価区間")
    if not meta.get("frames") and not constraints.get("frames"):
        audit.unknown.add("接触の意図と支持区間は未指定。接地推定では演技の意味を検証できません")
    # Never let good scores for the opposite side cover up a missing axis.
    slots = len(times)*8
    checked = sum(v["compared"] for v in audit.leg_measurements.values())
    legs_complete = checked==slots and len(audit.leg_measurements)==8 and all(
        v["compared"]==len(times) for v in audit.leg_measurements.values())
    leg_summary = dict(expected=slots, compared=checked,
                       status="complete" if legs_complete else "partial" if checked else "unavailable",
                       required=leg_rest_axes or constraints.get("require_leg_reference",False))
    if audit.segments:leg_summary.update(audit.segments.summary())
    if leg_summary["required"] and not legs_complete:
        missing.add(f"股関節・膝の姿勢別比較が不足 ({checked}/{slots})")
    for side,hand in audit.hands.items():
        hand["unmeasured_bones"]=[f"{d}{n}.{side}" for d in DIGITS for n in (1,2,3)
            if hand["finger_samples"].get(f"{d}{n}.{side}",0)<len(times)]
        if hand["unmeasured_bones"]:audit.unknown.add(side+"の指屈曲の未測定箇所 "+", ".join(hand["unmeasured_bones"]))
    audit.unknown.update(missing)
    # The regular grid alone cannot reveal clean samples at fractional keys.
    indices = {t:i for i,t in enumerate(times)}
    for row in audit.rows:
        row["sample_index"] = indices.get(row["frame"])
    return {**({"body_profile":profile,"limit_scope":"character" if audit.character_limits else "standard_only"} if profile else {}),
            **({"character_limits":audit.character_limits} if audit.character_limits else {}),
            "frames":[first,last],"fps":fps,"frame_count":last-first+1,"rig":r.obj.name,"mapped_roles":sorted(r.names),"metrics":metrics,
            "body_shape":sections.result(len(times)) if sections else {"unavailable":section_reason},
            "coverage":{"required":dict(required),"missing":sorted(missing),"sample_count":len(times),"step_frames":1/divisions,
                        "minimum_hz":round(fps*divisions,4),"extra_key_times":len(times)-((last-first)*divisions+1),
                        "unmeasured":[k for k,v in metrics.items() if not v["observations"]],
                        "objects":sorted(prop_names),"naturalness":"not_rated",
                        "limitations":sorted(audit.unknown),
                        **({"sole_tracking":patches.counts} if patches else {}),
                        "hands":audit.hands,"leg_reference":leg_summary,"com":com_scope,
                        "posterior_extension":audit.posterior,
                        "leg_skips":{k:v["skipped"] for k,v in audit.leg_measurements.items() if v["skipped"]},
                        "interpretation":"指定範囲での測定。未実施の項目や動きの自然さは合否に含めません",
                        "status":"incomplete" if missing else "findings" if audit.rows else "measured"},
            "reference_fixture":bool(r.obj.get("hm_sample",False)),"bundled_actor":r.obj.get("hm_actor"),
            **({"rest_digits":meta["rest_digits"]} if meta.get("rest_digits") else {}),
            "leg_profile":r.leg_profile["label"] if r.leg_profile else None,
            "leg_components":audit.leg_measurements,"elbow_guide_skipped":audit.elbow_skipped,
            "elbow_guide_readings":sorted(audit.elbow_readings,key=lambda item:(item["frame"],item["side"])),
            "intent_sequence":meta.get("sequence",[]),"hand_phrasing":hand_phrasing,
            "surface_measurements":evidence,
            "support":{"explicit_samples":slide_counts["explicit"],"inferred_samples":slide_counts["inferred"],
                       "floor_velocity_m_s":floor_speed,"inferred_slide_flags":sum(
                           x["code"]=="foot_slide" and x.get("contact_source")=="inferred" for x in audit.rows)},
            "surface_floor":{"world_z":floor_base,"source":"specified" if "floor_z" in constraints else "demo" if surface_floor_known else "inferred"},
            "reference_surface":meta.get("reference_surface"),
            "arm_clearance":meta.get("arm_clearance"),
            **({"object_grips":[cue.data for cue in tools],"grip_clearance":offsets} if tools else {}),
            **({"box_grasps":[cue.data for cue in grips]} if grips else {}),
            **({"hand_clearances":[cue.data for cue in clearances]} if clearances else {}),
            **({"arm_returns":[cue.data for cue in returns]} if returns else {}),
            **({"box_lifts":[lift.data for lift in lifts]} if lifts else {}),
            **({"box_rests":[rest.data for rest in rests]} if rests else {}),
            **({"box_pairs":[list(pair) for pair in pairs]} if pairs else {}),
            **({"hand_openings":[cue.data for cue in openings]} if openings else {}),
            **({"hand_transits":[trip.data for trip in transits]} if transits else {}),
            "offer_holds":[wait.data for wait in waits],"fk_bridges":meta.get("fk_bridges",[]),
            "issues":audit.rows,"unknown":sorted(audit.unknown),"seconds":round(time.perf_counter()-start_time,3),
            "mesh_edges_per_frame":{obj.name:len(edges) for obj,_,edges,_ in mesh_data},
            "intersection_history":audit.intersections.summary(len(times)),
            "strain_history":{obj.name:dict(ref.history.summary(len(times)),
                               excluded_short_edges=len(ref.ids)-len(edges))
                               for obj,_,edges,_ in mesh_data for ref in (references[obj],)},
            **({"stance_shift":shift} if shift else {}),
            **({"shoulder_contour":contour.data} if contour is not None else {}),
            **({"shoulder_attachment":attachment} if shoulder_parts else {}),
            **({"head_attachment":head_joint} if rolling_head else {}),
            **({"held_items":linked.data} if linked else {}),
            **({"hand_attachments":carried} if carried else {}),
            "com_kinematics":kinetics if kinetics["measured_transitions"] else None,"human_naturalness":None,"ai_naturalness":None}
