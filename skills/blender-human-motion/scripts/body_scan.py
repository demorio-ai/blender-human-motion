"""Actor-specific, non-clinical calibration on the evaluated skin of an idle rig."""
import hashlib
import json
import bpy
import numpy as np
from mathutils import Matrix
from intent import ANATOMY
from rig import Pose, SIDES, rotate
from body_profile import skinned,measure
from body_motion import check_controls
from contact import coords,transform,measurements,add_surfaces,count_pairs
from mesh_strain import edge_ids,lengths
import character

KEY="hm_calibration_v1"
VERSION=3


def neutral_shapes(meshes, fresh):
    """Allow an untouched relative Basis only. No key is muted or reset."""
    for ob in meshes:
        keys=ob.data.shape_keys
        if not keys:continue
        ad=keys.animation_data
        reason=None
        if fresh:reason="新規リグにシェイプキーあり"
        elif not keys.use_relative or ob.show_only_shape_key:reason="絶対形状または単独表示"
        elif ad and (ad.action or ad.drivers or any(t.strips for t in ad.nla_tracks)):
            reason="シェイプキーに動作または制御あり"
        elif any(k.value!=0 for k in list(keys.key_blocks)[1:]):reason="シェイプキーの値が0以外"
        elif not keys.reference_key or len(keys.reference_key.data)!=len(ob.data.vertices):
            reason="基準形状の頂点数が不一致"
        else:
            points=np.empty(3*len(ob.data.vertices),np.float32)
            keys.reference_key.data.foreach_get("co",points)
            if not np.array_equal(points,coords(ob.data).ravel()):reason="基準形状がメッシュと不一致"
        if reason:
            raise ValueError(f"{ob.name} の変形校正を保留（{reason}）。設定を残すには「変形と接触を試して生成」を外すか --fit-body で検査してください")

def signature(r,meshes):
    h=hashlib.sha256()
    def put(data):
        h.update(json.dumps(data,separators=(",",":"),sort_keys=True).encode())
    put([VERSION,r.names,bpy.context.scene.unit_settings.scale_length,ANATOMY["families"]])
    for b in r.obj.data.bones:
        put([b.name,b.parent.name if b.parent else None,list(b.head_local),list(b.tail_local),
             [list(row) for row in b.matrix_local],b.use_deform])
    for o in [r.obj,*meshes]:
        put([o.name,[list(row) for row in o.matrix_world],o.hide_render])
    for ob in meshes:
        from flank import fingerprint
        fingerprint(ob,put,h)
        if ob.data.shape_keys:put(["neutral_relative_basis",ob.data.shape_keys.reference_key.name])
        h.update(coords(ob.data).tobytes())
        h.update(edge_ids(ob.data).tobytes())
        loops=np.empty(len(ob.data.loops),np.int32)
        ob.data.loops.foreach_get("vertex_index",loops)
        h.update(loops.tobytes())
        put([g.name for g in ob.vertex_groups])
        put([p.loop_total for p in ob.data.polygons])
        for v in ob.data.vertices:
            # Reassigning the same skin may reorder Blender group entries.
            put(sorted((g.group,g.weight) for g in v.groups if g.weight!=0.))
        put([(m.type,m.show_viewport,m.show_render,getattr(m,"iterations",None),
              getattr(m,"factor",None),getattr(m,"use_deform_preserve_volume",None),
              getattr(m,"vertex_group",None),getattr(m,"smooth_type",None)) for m in ob.modifiers])
    return h.hexdigest()


def ranges():
    f=ANATOMY["families"]
    # The neck swing recommendation is an animation prior, not a diagnosis.
    neck=f["neck"]["recommended"]["swing"]
    return dict(wrist_flexion=f["wrist"]["reference"]["flexion"],
                wrist_deviation=f["wrist"]["reference"]["deviation"],
                elbow_flexion=f["elbow"]["reference"]["flexion"],
                head_pitch=neck,head_yaw=neck,
                shoulder=f["shoulder"]["recommended"]["elevation"],
                hip=f["hip"]["recommended"]["flexion"],knee=f["knee"]["recommended"]["flexion"],
                ankle=f["ankle"]["recommended"]["flexion"])


def pose_for(r,name,degrees,side):
    p=Pose(r)
    if name.startswith("head"):
        axis=r.left if name=="head_pitch" else r.up
        p.joint("neck",axis,degrees*.46)
        p.set_delta("head",rotate(axis,degrees))
    elif name.startswith("wrist"):
        v,n,b=r.palm_axes(side)
        p.joint("hand."+side,v.cross(n if name=="wrist_flexion" else b),degrees)
    elif name=="elbow_flexion":
        from audit import elbow_flexion
        axis=r.point("forearm."+side)-r.point("upper_arm."+side)
        rest=elbow_flexion(r,p,side)
        if rest is None:raise ValueError("肘の初期角度を測定できません")
        p.joint("forearm."+side,axis.cross(r.front),degrees-rest)
    else:
        role,sign={"shoulder":("upper_arm",-1),"hip":("thigh",-1),"knee":("shin",1),"ankle":("foot",-1)}[name]
        p.joint(role+"."+side,r.left,sign*degrees)
    return p


def scan(r,meshes):
    bones=r.obj.pose.bones
    backup=[(b,b.matrix_basis.copy()) for b in bones]
    probes=measurements(r,meshes)
    pairs=[("head","arm."+s) for s in SIDES]+[
           (a+"."+s,b) for s in SIDES for a,b in (("hand","torso"),("hand","head"),("forearm","head"),
           ("forearm","torso"),("hand","forearm."+s),("hand","lower."+s))]
    pairs.append(("lower.L","lower.R"))
    refs={}
    for ob in meshes:
        e=edge_ids(ob.data)
        d=lengths(transform(ob.matrix_world,coords(ob.data)),e)
        if not len(d) or d.min()<1e-9:raise ValueError("長さゼロの辺を含むスキンです")
        refs[ob]=(e,d)
    from body_shape import choose
    surface,reason=choose(r,meshes)
    def probe(p,ratios=None):
        for b in bones:
            b.matrix_basis=p.q[b.name].to_matrix().to_4x4() if b.name in p.q else Matrix.Identity(4)
        bpy.context.view_layer.update()
        graph=bpy.context.evaluated_depsgraph_get()
        parts={}
        peak=1.
        for ob,(e,rest) in refs.items():
            skin=ob.evaluated_get(graph)
            if len(skin.data.vertices)!=len(ob.data.vertices) or not np.array_equal(e,edge_ids(skin.data)):
                raise ValueError("試験中に形状の接続が変わりました")
            pts=coords(skin.data)
            ratio=lengths(transform(skin.matrix_world,pts),e)/rest
            if not np.isfinite(ratio).all():raise ValueError("頂点の変形値が有限ではありません")
            peak=max(peak,float(ratio.max()),1./max(1e-8,float(ratio.min())))
            if ratios is not None and surface and ob.name==surface.name:
                values=surface.measure(r.obj.evaluated_get(graph),skin.matrix_world,pts)
                for k,v in values.items():
                    if v and not surface.sections[k].limb:
                        ratios[k]=round(float(v[0]/surface.sections[k].rest[0]),5)
            add_surfaces(parts,probes[ob.name],skin.matrix_world,pts)
        hits={a+"/"+b:int(count_pairs(parts,a,b)) for a,b in pairs if a in parts and b in parts}
        return peak,hits
    records=[]
    limits={}
    envelope={}
    try:
        neutral,start=probe(Pose(r))
        if neutral>3. or not start:raise ValueError("中立時の変形または測定面を確認してください")
        for axis,(lo,hi) in ranges().items():
            results=[]
            for side in (("",) if axis.startswith("head") else SIDES):
                span=[]
                for target in (lo,hi):
                    ok=0.
                    for x in ([target] if not target else [target*i/4 for i in range(1,5)]):
                        peak,hits=probe(pose_for(r,axis,x,side))
                        extra={k:v for k,v in hits.items() if v>start[k]}
                        passed=peak<=3. and not extra
                        records.append(dict(axis=axis,side=side,degrees=x,peak=round(peak,5),
                                            new_intersections=extra,passed=passed))
                        if not passed:
                            # A coarse first step can hide a small viable range.
                            # Keep the failed probe. Refine only towards neutral.
                            if not ok and x and axis in ("head_pitch","head_yaw","wrist_flexion","wrist_deviation","elbow_flexion"):
                                for level in range(1,5):
                                    step=x/(2**level)
                                    peak,hits=probe(pose_for(r,axis,step,side))
                                    extra={k:v for k,v in hits.items() if v>start[k]}
                                    passed=peak<=3. and not extra
                                    records.append(dict(axis=axis,side=side,degrees=step,peak=round(peak,5),
                                                        new_intersections=extra,passed=passed,refinement=level))
                                    if passed:
                                        ok=step
                                        break
                            break
                        ok=x
                    span.append(ok)
                results.append(span)
                envelope[axis+("."+side if side else "")]=span
            if axis in ("head_pitch","head_yaw","wrist_flexion","wrist_deviation","elbow_flexion"):
                low=max(x[0] for x in results)
                high=min(x[1] for x in results)
                if low>=high:
                    detail=[(q["side"],q["degrees"],q["peak"],q["new_intersections"]) for q in records
                            if q["axis"]==axis and not q["passed"]]
                    raise ValueError("試験に通る範囲を確認できません "+axis+
                        "。自動校正を保留。標準条件での検査は --fit-body。左右・角度・最大伸縮比・交差 "+str(detail[-2:]))
                limits[axis]=[low,high]
        combinations=[]
        for name,p in compound(r):
            ratios={}
            peak,hits=probe(p,ratios)
            combinations.append(dict(test=name,peak=round(peak,5),ratios=ratios,chest_ratio=ratios.get("chest"),
                                     flank_growth={k:round(v[0],6) for k,v in surface.flank.items()
                                                   if v[1]>.78} if surface else {},
                                     arm_offsets={k:round(v,5) for k,v in surface.offsets.items()} if surface else {},
                                     new_intersections={k:v for k,v in hits.items() if v>start[k]}))
    finally:
        for b,m in backup:b.matrix_basis=m
        bpy.context.view_layer.update()
    return dict(version=VERSION,source="surface_probes",limits=limits,probed_ranges=envelope,
                baseline_strain=neutral,baseline_pairs=start,probes=records,medical_rom=False,
                compound_probes=combinations,section_unavailable=reason)


def compound(r):
    # Animation stress poses in degrees, not estimates of anatomical range.
    if all(n+s in r.names for n in ("upper_arm","clavicle") for s in (".L",".R")):
        for name,up,slant,roll,collar,lean,sides in (
                ("overhead",120,0,0,16,0,"LR"), ("reach",150,.2,.1,8,6,"LR"),
                ("arching",145,.55,-.05,36,-12,"LR"), ("wide",132,.8,-.14,45,-14,"LR"),
                ("raise",150,.38,0,20,0,"LR"), ("high",165,.15,.10,10,4,"LR"),
                ("one.L",145,.15,.12,12,0,"L"), ("one.R",145,.15,.12,12,0,"R")):
            p=Pose(r)
            p.joint("spine",r.left,lean)
            p.joint("chest",r.left,lean)
            for side,sign in (("L",1),("R",-1)):
                if side in sides:
                    p.joint("clavicle."+side,r.front,collar*sign)
                    axis=-r.left+r.front*sign*slant-r.up*sign*roll
                    p.set_delta("upper_arm."+side,p.delta("chest") @ rotate(axis,up))
            yield name,p
    for side,sign in (("L",1),("R",-1)):
        p=Pose(r)
        p.joint("spine",r.up,sign*22.)
        p.joint("chest",r.up,sign*24.)
        p.joint("thigh."+side,r.left,-58.)
        p.joint("shin."+side,r.left,80.)
        yield "turn."+side,p
    p=Pose(r)
    p.joint("spine",r.left,24.)
    p.joint("chest",r.left,14.)
    for side in (".L",".R"):
        p.joint("thigh"+side,r.left,-90.)
        p.joint("shin"+side,r.left,115.)
    yield "squat",p


def try_shoulder(r,meshes,baseline):
    from auto_rig import read_weights,apply_profile,SHOULDERS
    from body_shape import ARM_OFFSET
    mesh,=meshes
    original=read_weights(mesh)
    iterations=mesh.modifiers[-1].iterations
    def passed(d):
        return {(p["axis"],p["side"],p["degrees"]) for p in d["probes"] if p["passed"]}
    def stats(d):
        rows=[p for p in d["compound_probes"] if p["test"]!="squat" and not p["test"].startswith("turn")]
        peak=max((p["peak"] for p in rows),default=1.)
        depth=min((p["chest_ratio"] for p in rows if p["chest_ratio"] is not None),default=None)
        drift=max((v for p in rows for v in p["arm_offsets"].values()),default=None)
        return dict(peak=peak,min_chest_ratio=depth,arm_offset=drift,observed=sum(p["chest_ratio"] is not None for p in rows))
    base=stats(baseline)
    if not base["observed"] or base["min_chest_ratio"]>.88 and base["peak"]<=3.:
        return baseline
    trials={"original":base}
    selected,best,score="original",baseline,None
    try:
        # Keep a passing primary bind. Extra support profiles are fallbacks
        # for proportions that fail the shoulder stress series.
        order=sorted(SHOULDERS,key=lambda key:key.startswith("support_"))
        for name in order:
            if name.startswith("support_") and score is not None:
                break
            apply_profile(r,mesh,original,name,iterations)
            try:
                d=scan(r,meshes)
            except ValueError as e:
                trials[name]={"reason":str(e)}
                continue
            t=stats(d)
            trials[name]=t
            reasons=[]
            if not passed(baseline)<=passed(d) or baseline["baseline_pairs"]!=d["baseline_pairs"]:
                reasons.append("単独姿勢または初期接触が悪化")
            if t["arm_offset"] is None or t["arm_offset"]>ARM_OFFSET:
                reasons.append("上腕からのずれ、または未測定")
            if t["peak"]>3.:
                reasons.append("複合姿勢で過伸縮")
            if t["observed"]!=8 or t["min_chest_ratio"]<max(.80,base["min_chest_ratio"]):
                reasons.append("胸の断面の不足")
            for b,c in zip(baseline["compound_probes"],d["compound_probes"]):
                if (any(c["new_intersections"].get(k,0)>b["new_intersections"].get(k,0)
                        for k in c["new_intersections"]) or c["peak"]>max(3.,b["peak"]+.001)
                        or any(c["ratios"].get(k,0.)<min(.75,v)-.001 for k,v in b["ratios"].items())):
                    reasons.append(c["test"]+" で干渉・変形または観測が悪化")
            t["rejected"]=reasons
            if not reasons:
                rating=(t["peak"]+2*max(0.,1.-t["min_chest_ratio"])+2*t["arm_offset"],name)
                if score is None or rating<score:
                    best,score,selected=d,rating,name
    finally:
        apply_profile(r,mesh,original,selected,iterations)
    return {**best,"initial_probes":baseline["probes"],"initial_compound":baseline["compound_probes"],
            "shoulder_adjusted":score is not None,"shoulder_profile":selected,"shoulder_trials":trials}


def try_legs(r,meshes,baseline):
    from auto_rig import leg_weights,read_weights,write_weights
    tests=baseline["compound_probes"]
    lower=[p for p in tests if p["test"]=="squat" or p["test"].startswith("turn.")]
    if not any(p["peak"]>3. for p in lower):return baseline
    mesh,=meshes
    original=read_weights(mesh)
    def passed(d):
        return {(p["axis"],p["side"],p["degrees"]) for p in d["probes"] if p["passed"]}
    trials=[]
    selected=None
    best=baseline
    try:
        for band,pelvis in ((.23,0.),(0.,.86),(.32,1.)):
            w=leg_weights(r,mesh,original,band,pelvis)
            write_weights(mesh,w)
            row=dict(knee_band=band,pelvis_strength=pelvis,chosen=False)
            trials.append(row)
            try:
                d=scan(r,meshes)
            except ValueError as e:
                row["rejected"]=[str(e)]
                continue
            reasons=[]
            if not passed(baseline)<=passed(d) or baseline["baseline_pairs"]!=d["baseline_pairs"]:
                reasons.append("単独姿勢または初期接触が悪化")
            row["peaks"]={v["test"]:v["peak"] for v in d["compound_probes"]}
            for a,b in zip(tests,d["compound_probes"]):
                if (b["peak"]>3. or any(count>a["new_intersections"].get(key,0)
                        for key,count in b["new_intersections"].items())
                        or any(b["ratios"].get(k,0)<min(v,.75)-.001 for k,v in a["ratios"].items())
                        or any(b["arm_offsets"].get(k,1.)>max(v,.25)+.001 for k,v in a["arm_offsets"].items())):
                    reasons.append(b["test"]+" の変形・干渉・測定範囲を確認")
            row["rejected"]=reasons
            if not reasons:
                row["chosen"]=True
                best,selected=d,w
                break
    finally:
        if selected is None:write_weights(mesh,original)
    return {**baseline,**best,"before_leg_probes":tests,"leg_trials":trials,
            "legs_adjusted":selected is not None}


def try_contour(r,meshes,baseline):
    """Keep a live corrective only on a new skin with reproducible side expansion."""
    from flank import attach,detach,LIMIT
    first=baseline["compound_probes"]
    def maximum(rows):
        return max((width for p in rows for width in p["flank_growth"].values()),default=None)
    peak=maximum(first)
    if peak is None or peak<=LIMIT:
        return {**baseline,"contour_adjusted":False,"contour_trials":[]}
    mesh,=meshes
    trials=[]
    def passed(d):
        return {(p["axis"],p["side"],p["degrees"]) for p in d["probes"] if p["passed"]}
    # Avoid taking up a very large measured displacement all at once.
    # A strong correction can instead compress short edges in the axilla.
    initial=max(.49,min(.63,round(.49/peak,2)))
    for gain in dict.fromkeys((initial,.49)):
        resources=attach(r,mesh,gain)
        if not resources:
            break
        keep=False
        row=dict(gain=gain,rejected=[])
        trials.append(row)
        try:
            try:
                current=scan(r,meshes)
            except ValueError as error:
                row["rejected"].append(str(error))
                continue
            reasons=row["rejected"]
            if not passed(baseline)<=passed(current) or current["baseline_pairs"]!=baseline["baseline_pairs"]:
                reasons.append("単独姿勢または初期接触が悪化")
            rows=current["compound_probes"]
            row["peak_before"]=peak
            row["peak_after"]=maximum(rows)
            if row["peak_after"] is None or row["peak_after"]>=peak-.02:
                reasons.append("脇の改善を確認できない")
            for a,b in zip(first,rows):
                if (b["flank_growth"].keys()!=a["flank_growth"].keys() or
                    any(b["flank_growth"][s]>max(v,LIMIT)+.001 for s,v in a["flank_growth"].items()) or
                    b["peak"]>max(3.,a["peak"]+.001) or
                    any(v>a["new_intersections"].get(k,0) for k,v in b["new_intersections"].items()) or
                    any(b["ratios"].get(k,0)<min(v,.75)-.001 for k,v in a["ratios"].items()) or
                    any(b["arm_offsets"].get(k,1.)>max(v,.25)+.001 for k,v in a["arm_offsets"].items())):
                    reasons.append(b["test"]+" で変形・干渉・観測が悪化")
            if not reasons:
                keep=True
                return {**baseline,**current,"contour_adjusted":True,"before_contour":first,
                        "contour_trials":trials,"contour_gain":gain}
        finally:
            if not keep:
                detach(mesh,resources)
    return {**baseline,"contour_adjusted":False,"contour_trials":trials}


def prepare(r,options,*,fresh=False):
    from body_profile import validate_limits
    check_controls(r,r.names)
    r.require(["head","neck","chest",*("hand."+s for s in SIDES)])
    if r.obj.animation_data and r.obj.animation_data.action:
        raise ValueError("校正は動作のない人物で実行してください")
    if any(abs(c.influence)>0 and not c.mute for b in r.obj.pose.bones for c in b.constraints):
        raise ValueError("制約のあるリグは独立したFK複製を使用してください")
    if any(max(abs(x-y) for row,row2 in zip(b.matrix_basis,Matrix.Identity(4)) for x,y in zip(row,row2))>.0001
           for b in r.obj.pose.bones):
        raise ValueError("骨の初期姿勢で校正してください")
    meshes=[o for o in skinned(r) if not o.hide_render]
    neutral_shapes(meshes,fresh)
    if not meshes or not measure(r)["ready"]:
        raise ValueError("校正には静止した全身とウェイト付きのスキンが必要です")
    prior=json.loads(r.obj.get("hm_actor_rules_v1","{}"))
    if not isinstance(prior,dict) or set(prior)-character.OPTIONS:
        raise ValueError("保存された人物条件を確認してください")
    options=character.merge(prior,options)
    strict=options.get("require_character_limits")
    if strict and not options.get("character_limits"):
        raise ValueError("作品条件が必須です。自動推定だけでは代用できません")
    stamp=signature(r,meshes)
    saved=json.loads(r.obj.get(KEY,"{}"))
    reused=(isinstance(saved,dict) and saved.get("signature")==stamp and saved.get("version")==VERSION
            and isinstance(saved.get("probes"),list) and isinstance(saved.get("limits"),dict))
    if not reused:
        saved=scan(r,meshes)
        if fresh:
            saved=try_shoulder(r,meshes,saved)
            saved=try_legs(r,meshes,saved)
            saved=try_contour(r,meshes,saved)
            stamp=signature(r,meshes)
        saved["signature"]=stamp
        saved["shape"]=measure(r)
        r.obj[KEY]=json.dumps(saved,separators=(",",":"),allow_nan=False)
    rules={k:v for k,v in options.items() if k in character.OPTIONS}
    r.obj["hm_actor_rules_v1"]=json.dumps(rules,allow_nan=False)
    estimated=validate_limits(saved["limits"])
    combined=character.merge({"character_limits":estimated},options)
    if "floor_z" not in combined:
        combined["floor_z"]=min(float(transform(ob.matrix_world,coords(ob.data))[:,2].min()) for ob in meshes)
    return combined,{**saved,"reused":reused,"authored_axes":sorted(options.get("character_limits",{})),
                     "removed_stale_paths":r.obj.get("hm_stale_visibility_paths","").splitlines(),
                     "effective_limits":combined["character_limits"]}
