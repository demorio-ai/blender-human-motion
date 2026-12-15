"""Portable, data-only motion recordings with bounded decompression."""
import gzip
import json
import math
import bpy
from mathutils import Quaternion
from mathutils import Vector
from animation import action_meta, ensure_writable, linearize, make_action, write_rotation
from audit import inspect
from clips import frames_of_reference, retarget_data
from rig import DIGITS, SIDES, ZERO, aliases, basis
from controls import finger_axis,digit_vector


def binding(r,axes):
    # Store only constant rest frames. An existing recording still contains
    # the original samples and plays through the original decoder without this block.
    body=basis(r.left,r.up).inverted()
    reference={role:list(body@q) for role,q in axes.items()}
    digits={}
    for side in SIDES:
        if not all(k+"."+side in r.names for k in ("hand","middle1","pinky1","index1")):continue
        for d in DIGITS:
            if not all(f"{d}{i}.{side}" in r.names for i in (1,2,3)):continue
            for i in (1,2,3):
                try:
                    digits[f"{d}{i}.{side}"]=list(body@basis(digit_vector(r,d,i,side),finger_axis(r,d,i,side)))
                except ValueError:continue
    return {"axes":reference,"digits":digits}


def restore_binding(p,recording,t,dest):
    src=recording["binding"]
    r=p.rig
    rows=recording["samples"]
    u=t*(len(rows)-1)
    idx=int(u)
    a,b=rows[idx],rows[min(len(rows)-1,idx+1)]
    body=basis(r.left,r.up)
    deltas={}
    for i,role in enumerate(recording["roles"],1):
        sample=Quaternion(a[i]).slerp(Quaternion(b[i]),u-idx)
        deltas[role]=sample@Quaternion(src["axes"][role]).inverted()
    for side in SIDES:
        # Biped toe markers and a long shoe bone do not have the same rest
        # pitch. Transport the *change* in orientation in the body frame.
        for part in ("foot","toe"):
            name=part+"."+side
            if name in deltas:
                p.set_delta(name,body@deltas[name]@body.inverted())
        for d in DIGITS:
            parent="hand."+side
            for i in (1,2,3):
                name=f"{d}{i}.{side}"
                if parent not in deltas or name not in src["digits"] or name not in dest["digits"]:break
                bend=deltas[parent].inverted()@deltas[name]
                src_to_local=body@Quaternion(dest["digits"][name])@Quaternion(src["digits"][name]).inverted()
                p.set_delta(name,p.delta(parent)@src_to_local@bend@src_to_local.inverted())
                parent=name


def transfer_goals(frame, transform, r=None, capture_space=False):
    goals={}
    for side,fields in frame.get("targets",{}).items():
        if side not in SIDES: continue
        hand={}
        for name in ("palm","finger"):
            if name in fields:
                vec=fields[name]
                if len(vec)!=3 or not all(type(n) in (int,float) and math.isfinite(n) for n in vec) or Vector(vec).length<1e-8:
                    raise ValueError("録画の目標方向が不正です")
                hand[name]=list((transform @ Vector(vec)).normalized())
        if fields.get("pinch") is True: hand["pinch"]=True
        if hand: goals[side]=hand
    result={k:frame[k] for k in ("motion","style","dynamic","event","phase","pause","blend") if k in frame}
    if "contacts" in frame: result["contacts"]=[s for s in frame["contacts"] if s in SIDES]
    if "face_amount" in frame:
        x=frame["face_amount"]
        if type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=1:
            raise ValueError("録画の表情量が不正です")
        result["face_amount"]=x
    if r and any(frame.get(k) for k in ("trajectory","planes","hand_support")):
        from recipes import ROLES,number,vector,string
        world=r.obj.matrix_world
        scale=(world.to_3x3()@(r.up*r.height)).length
        origin=world@r.point("hips")
        origin.z=0
        def convert(v):
            xyz=Vector(vector(v,limit=100000))
            local=transform@(xyz-origin)/r.height if capture_space else origin+transform@(xyz*r.height)
            return list(local)
        if frame.get("hand_support"):
            result["hand_support"]={k:number(v,-100000,100000)*(1/scale if capture_space else scale)
                                    for k,v in frame["hand_support"].items() if k in SIDES}
        for field in ("trajectory","planes"):
            group={}
            for key,spec in frame.get(field,{}).items():
                role=spec["role"] if field=="planes" else key
                if role not in ROLES:raise ValueError("録画に不明な接触部位があります")
                entry=dict(world=convert(spec["world"]),mm=number(spec["mm"],.5,50))
                if field=="planes":
                    n=(transform@Vector(vector(spec["normal"]))).normalized()
                    if n.length<.99 or type(spec["lock"]) is not bool:raise ValueError("録画の接触条件が不正です")
                    obj=spec["object"]
                    if obj is not None:string(obj,128)
                    entry.update(role=role,object=obj,lock=spec["lock"],normal=list(n),center=convert(spec["center"]))
                group[string(key,60)]=entry
            if group:result[field]=group
    result["targets"]=goals
    return result


def capture(r,path,require_clear=False):
    r.require()
    scene = bpy.context.scene
    result = inspect(r,constraints={"half_frames":True} if require_clear else {})
    from facial import FACE_ERROR
    if any(s.startswith(FACE_ERROR) for s in result["coverage"]["missing"]):
        raise ValueError(FACE_ERROR+"。表情を録画する前に元の指示と制御先を確認してください")
    if require_clear and result["issues"]:
        raise ValueError("数値検査に指摘が残っています。録画を合格ライブラリに登録できません")
    if require_clear and result["coverage"]["missing"]:
        raise ValueError("必要な検査が未完了です: "+", ".join(result["coverage"]["missing"]))
    if result["frame_count"]>24000: raise ValueError("録画区間が長すぎます")
    body = basis(r.left,r.up).inverted()
    axes = frames_of_reference(r)
    roles = list(r.names)
    samples = []
    goals=[]
    meta=action_meta(r)
    old = scene.frame_current
    try:
        for f in range(scene.frame_start,scene.frame_end+1):
            scene.frame_set(f)
            evaluated=r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            pb = evaluated.pose.bones
            hip = (pb[r.names["hips"]].head-r.point("hips"))/r.height
            row = [[round(hip.dot(v),7) for v in (r.left,r.front,r.up)]]
            for role in roles:
                n = r.names[role]
                q = body @ pb[n].matrix.to_quaternion() @ r.rot[n].inverted() @ axes[role]
                row.append([round(v,7) for v in q])
            samples.append(row)
            if meta.get("frames"):
                transform=body.to_matrix() @ evaluated.matrix_world.to_3x3().inverted()
                frame=meta["frames"].get(str(f),{})
                goal=transfer_goals(frame,transform,r,True)
                # Carry only the verified, normalized facial cue, never arbitrary
                # channel names or mesh IDs from a different character.
                if frame.get("facial"):
                    if any(result["metrics"][k]["flagged"] for k in ("face_shape","gaze_rotation")):
                        raise ValueError("表情が指示から外れているため、先に左右の制御を確認してください")
                    c=frame["facial"][0]
                    goal["face_amount"]=min(1.,abs(c["value"])/(.22 if "bone" in c else 1.))
                goals.append(goal)
    finally: scene.frame_set(old)
    data = {"format":"human-motion/1","fps":result["fps"],"roles":roles,"samples":samples,"binding":binding(r,axes),
            "numeric_findings":len(result["issues"]),"frame_count":len(samples),
            "channels":"armature-local skeletal rotations and normalized pelvis trajectory","head_frame":"anatomical",
            "source_action":r.obj.animation_data.action.name if r.obj.animation_data and r.obj.animation_data.action else None}
    if goals:
        data["goals"]=goals
        data["sequence"]=[{k:item[k] for k in ("motion","side","overlay","speed","seconds","emotion","intensity","hold","style","performance","performance_amount","elbow_offset_deg","pause_at","pause_seconds","recipient","recover") if k in item}
                          for item in meta.get("sequence",[])]
        data["goal_space"]="actor rest frame"
        data["rolling_support"]=bool(meta.get("rolling_support"))
    with gzip.open(path,"wt",encoding="utf8") as out: json.dump(data,out,separators=(",",":"),allow_nan=False)
    return {k:v for k,v in data.items() if k not in ("roles","samples","goals","binding")}


def read_recording(path):
    with gzip.open(path,"rb") as file: payload = file.read(32_000_001)
    if len(payload)>32_000_000: raise ValueError("録画が展開サイズの上限を超えています")
    data = json.loads(payload)
    if data.get("format")!="human-motion/1": raise ValueError("録画形式が不明です")
    roles,rows = data["roles"],data["samples"]
    if not isinstance(roles,list) or not roles or len(set(roles))!=len(roles) or set(roles)-aliases().keys():
        raise ValueError("録画の部位名が不正です")
    if not 1<=len(rows)<=24000 or not 1<=data["fps"]<=240: raise ValueError("録画のフレーム数・fpsが不正です")
    if "goals" in data and (not isinstance(data["goals"],list) or len(data["goals"])!=len(rows)):
        raise ValueError("録画の目標と姿勢のフレーム数が違います")
    if "binding" in data:
        base=data["binding"]
        if not isinstance(base,dict) or not all(isinstance(base.get(k),dict) for k in ("axes","digits")):
            raise ValueError("録画の基準姿勢が不正です")
        if set(base["axes"])!=set(roles) or set(base["digits"])-set(roles):
            raise ValueError("録画の基準骨を確認してください")
        for q in list(base["axes"].values())+list(base["digits"].values()):
            if not isinstance(q,list) or len(q)!=4 or not all(type(x) in (int,float) and math.isfinite(x) for x in q) or abs(sum(x*x for x in q)-1)>.001:
                raise ValueError("録画の基準回転が不正です")
    for row in rows:
        if len(row)!=1+len(roles): raise ValueError("録画の列数が不正です")
        for i,v in enumerate(row):
            if len(v)!=(4 if i else 3) or not all(type(x) in (int,float) and math.isfinite(x) and abs(x)<10000 for x in v):
                raise ValueError("録画に不正な座標があります")
            if i and abs(sum(x*x for x in v)-1)>.02: raise ValueError("単位クォータニオンを指定してください")
    return data


def replay(r,path):
    ensure_writable(r)
    data = read_recording(path)
    r.require(data["roles"])
    scene = bpy.context.scene
    fps = scene.render.fps/scene.render.fps_base
    count=max(1,round((len(data["samples"])-1)*fps/data["fps"])+1)
    if count>24000: raise ValueError("再生フレーム数が上限を超えました")
    previous=r.obj.animation_data.action if r.obj.animation_data else None
    slot=r.obj.animation_data.action_slot if previous else None
    action=make_action(r,"Replay · "+str(data.get("source_action") or "Motion")[:50])
    if previous:action["hm_original_action"]=previous.name
    if slot:action["hm_original_slot"]=slot.identifier
    previous={}
    targets={}
    body=basis(r.left,r.up).to_matrix()
    dest=binding(r,frames_of_reference(r)) if "binding" in data else None
    for i in range(count):
        phase=i/max(1,count-1)
        p=retarget_data(r,data,phase,anatomical_head=data.get("head_frame")=="anatomical")
        if dest:restore_binding(p,data,phase,dest)
        if "goals" in data:
            scene.frame_set(i+1)
            transform=r.obj.matrix_world.to_3x3() @ body
            goal=data["goals"][round(phase*(len(data["samples"])-1))]
            targets[str(i+1)]=transfer_goals(goal,transform,r)
        for role in data["roles"]:
            name=r.names[role]
            write_rotation(r.obj.pose.bones[name],p.q[name],i+1,previous)
        hip=r.obj.pose.bones[r.names["hips"]]
        hip.location=p.loc.get(hip.name,ZERO)
        hip.keyframe_insert(data_path="location",frame=i+1,group=hip.name)
    linearize(action)
    scene.frame_start,scene.frame_end=1,count
    scene.frame_set(1)
    from surface import correct_reference_surface
    meta={"version":1,"sequence":data.get("sequence",[]),"frames":targets,"unknown":[],"rolling_support":data.get("rolling_support") is True}
    if any("face_amount" in f for f in targets.values()):
        from facial import write_face
        write_face(r,meta,recorded=True)
        linearize(action)
    if dest and targets and r.obj.get("hm_bundled_actor"):
        from contact import fit_supports
        # A recording may predate event labels. Never infer a chair from a file.
        support={"sequence":[{"motion":""}],"frames":{k:dict(motion=v.get("motion",""),event=0,phase=v.get("phase",0),
                            contacts=v.get("contacts",[])) for k,v in targets.items()}}
        meta["support_fit"]=fit_supports(r,scene,support)
        linearize(action)
    surface=correct_reference_surface(r,action,frames=targets)
    if surface: meta["reference_surface"]=surface
    action["hm_metadata"]=json.dumps(meta,separators=(",",":"))
    return {"action":action.name,"frame_count":count,"recorded_fps":data["fps"]}
