"""Only drive unambiguous eye pairs or named shape keys. Do not infer a gaze from the head."""
import bpy
import math
from mathutils import Quaternion
from controls import ease

EYES=(("eye.L","eye.R"),("LeftEye","RightEye"),("eye_l","eye_r"),("Bip01 LEye","Bip01 REye"),("J_Adj_L_FaceEye","J_Adj_R_FaceEye"))
LIDS=(("blink",),("eye_blink_left","eye_blink_right"),("eyeblinkleft","eyeblinkright"),
      ("ak_09_eyeblinkleft","ak_10_eyeblinkright"))

def controls(r,kind,side,missing=None):
    # Prefer the two bones to a second, potentially additive set of shape keys.
    if kind=="gaze" and not r.obj.get("hm_plain_head"):
        pairs=[pair for pair in EYES if any(name in r.rot for name in pair)]
        if pairs:
            if len(pairs)!=1 or not all(name in r.rot for name in pairs[0]):return []
            if any(r.obj.pose.bones[n].constraints for n in pairs[0]):return []
            head=r.obj.data.bones.get(r.names["head"])
            if any(head not in r.obj.data.bones[n].parent_recursive for n in pairs[0]):return []
            return [{"bone":name} for name in pairs[0]]
    found=[]
    for obj in bpy.context.scene.objects:
        if obj.type!="MESH" or not obj.data.shape_keys or obj.find_armature()!=r.obj: continue
        keys=obj.data.shape_keys
        pool={k.name.lower():k for k in list(keys.key_blocks)[1:]}
        if len(pool)!=len(keys.key_blocks)-1:return []
        options=LIDS if kind=="blink" else (("lookleft" if side=="L" else "lookright",),)
        pairs=[pair for pair in options if any(n in pool for n in pair)]
        if not pairs:continue
        ad=keys.animation_data
        if (len(pairs)!=1 or not all(n in pool for n in pairs[0]) or not keys.use_relative or
            obj.data.users>1 or obj.library or obj.data.library or keys.library or
            (ad and (ad.drivers or any(not t.mute and t.strips for t in ad.nla_tracks)))):
            return []
        for n in pairs[0]:
            key=pool[n]
            if key.mute or key.slider_max<1 or key.slider_min>0:
                if missing is not None:missing.add(kind+"："+obj.name+"/"+key.name+" が無効または範囲外")
                return []
            found.append({"mesh":obj.name,"shape":key.name})
    return found

KINDS=("blink","gaze")
FACE_ERROR="瞬き・視線の記録を確認できません"

def fingerprint(meta):
    """Identify the intended channels even if an entire event disappears later."""
    import json,hashlib
    items=[(i,e["motion"],e.get("side")) for i,e in enumerate(meta.get("sequence",[]))
           if e.get("motion") in KINDS]
    rows=[(k,f.get("event"),f.get("motion"),f.get("facial")) for k,f in meta["frames"].items()
          if "facial" in f or f.get("motion") in KINDS]
    payload=json.dumps([items,sorted(rows)],sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def matched(records,channels,side):
    if not isinstance(records,list) or not channels or len(records)!=len(channels):return False
    for c,expected in zip(records,channels):
        if not isinstance(c,dict):return False
        v=c.get("value")
        if type(v) not in (int,float) or not -1<=v<=1:return False
        if c!=dict(expected,value=v) or v!=records[0]["value"]:return False
        if "bone" in expected:
            if not 0<=v*(1 if side=="L" else -1)<=.22:return False
        elif v<0:return False
    return True


def prepare(r,meta,action,overrides,missing):
    """Validate the original event before merging overrides or interpolating."""
    frames=meta["frames"]
    events={i:item for i,item in enumerate(meta.get("sequence",[])) if item.get("motion") in KINDS}
    seen={i:[] for i in events}
    expected={}
    invalid=set()
    def fail(reason):missing.add(FACE_ERROR+"（"+reason+"）")
    if meta.get("face_record") is not None or (action and "hm_face_spec" in action):
        try:token=fingerprint(meta)
        except (ValueError,TypeError,RecursionError):token=None
        if not token or meta.get("face_record")!="v1" or not action or action.get("hm_face_spec")!=token:
            fail("保存時の目標と不一致")
    for key,row in frames.items():
        event=row.get("event")
        item=events.get(event) if type(event) is int else None
        if not item and "facial" not in row and row.get("motion") not in KINDS:continue
        channels=row.pop("facial",None)
        if not item or item.get("motion")!=row.get("motion") or item.get("side") not in ("L","R"):
            fail("動作・左右・区間の対応")
            continue
        seen[event].append(int(key))
        pair=(item["motion"],item["side"])
        if pair not in expected:expected[pair]=controls(r,*pair,missing=missing)
        if matched(channels,expected[pair],item["side"]):
            row["facial"]=channels
        elif (channels is not None or expected[pair]) and event not in invalid:
            invalid.add(event)
            fail("コマ "+key+" の左右・値・対応先")
        # A rig without eyes has a separate missing-coverage message in measure().
    for index,keys in seen.items():
        if not keys or len(keys)!=max(keys)-min(keys)+1:
            fail("区間 "+str(index+1)+" に欠落")
    for key,extra in overrides.items():
        saved=frames.get(key,{})
        if "facial" in extra:
            fail("追加指定による目標の差し替え")
            del extra["facial"]
        if saved.get("motion") in KINDS or extra.get("motion") in KINDS:
            for field in ("motion","event"):
                if field in extra and extra.pop(field)!=saved.get(field):
                    fail("追加指定による区間の変更")


def write_face(r,meta,recorded=False):
    from animation import write_rotation,isolate_face_action,linearize
    import performance
    prepared=set()
    backups={}
    prev={}
    for event,item in enumerate(meta["sequence"]):
        motion=item["motion"]
        if motion not in ("blink","gaze"):continue
        side=item["side"]
        channels=controls(r,motion,side)
        if not channels:
            meta["unknown"].append(motion+"：対応する顔コントロールなし、片側のみ、共有中または曖昧")
            continue
        samples=[(int(n),v,0. if recorded else performance.phase(v["phase"],performance.amount(item)))
                 for n,v in meta["frames"].items() if v.get("event")==event]
        if not samples or (recorded and any("face_amount" not in v for _,v,_ in samples)):
            meta["unknown"].append(motion+"：表情の録画値が不足")
            continue
        # Center on a real key so the eyelids close even in very short takes.
        center=min((x for _,_,x in samples),key=lambda x:abs(x-.48))
        for control in channels:
            bone=control.get("bone")
            if bone:
                axis=r.rot[bone].inverted() @ r.up
            else:
                keys=bpy.context.scene.objects[control["mesh"]].data.shape_keys
                if keys not in prepared:
                    ad=keys.animation_data
                    backups[keys]={"mesh":control["mesh"],"values":{},
                        "source":ad.action.name if ad and ad.action else None,
                        "slot":ad.action_slot.identifier if ad and ad.action_slot else None}
                isolate_face_action(keys,prepared)
                key=keys.key_blocks[control["shape"]]
                backups[keys]["values"].setdefault(key.name,key.value)
                if keys.animation_data and keys.animation_data.action:
                    from repair import remove_interval
                    ad=keys.animation_data
                    remove_interval(ad.action,{key.path_from_id("value")},samples[0][0],samples[-1][0],ad.action_slot)
            for n,row,phase in samples:
                if recorded:
                    value=row["face_amount"]
                elif motion=="blink":
                    value=ease(1-abs(phase-center)/.085)
                else:
                    value=ease(phase*2)
                if bone:
                    value*=.22*(1 if side=="L" else -1)
                    write_rotation(r.obj.pose.bones[bone],Quaternion(axis,value),n,prev)
                else:
                    key.value=value
                    key.keyframe_insert(data_path="value",frame=n)
                row.setdefault("facial",[]).append(dict(control,value=value))
            if not bone:
                ad=keys.animation_data
                linearize(ad.action,{key.path_from_id("value")},(samples[0][0],samples[-1][0]),ad.action_slot)
    if any(row.get("facial") for row in meta["frames"].values()):
        meta["face_record"]="v1"
        r.obj.animation_data.action["hm_face_spec"]=fingerprint(meta)
    if backups:
        meta["face_backups"]=[dict(entry,candidate=keys.animation_data.action.name) for keys,entry in backups.items()]

def restore_face(r,current,destination):
    from animation import action_meta
    if not current or current==destination:return
    # A local arm repair of an already generated take keeps the same facial take.
    import json
    if destination and json.loads(destination.get("hm_metadata","{}")).get("face_backups")==action_meta(r).get("face_backups"):return
    for info in action_meta(r).get("face_backups",[]):
        obj=bpy.context.scene.objects.get(info["mesh"])
        keys=obj.data.shape_keys if obj and obj.type=="MESH" and obj.find_armature()==r.obj else None
        ad=keys.animation_data if keys else None
        if not ad or not ad.action or ad.action.name!=info["candidate"] or obj.data.users>1:
            raise ValueError("表情Actionが変更されているため元の状態を確認してください")
        ad.action=bpy.data.actions[info["source"]] if info["source"] else None
        if info["slot"]:ad.action_slot=next(s for s in ad.action.slots if s.identifier==info["slot"])
        for name,value in info["values"].items():keys.key_blocks[name].value=value

def measure(audit,required,missing,r,p,graph,frame,f):
    kind=frame.get("motion")
    if kind not in ("blink","gaze"):return
    if not frame.get("facial"):
        missing.add(kind+"：顔の目標と左右の対応が未記録")
        return
    for c in frame["facial"]:
        target=c["value"]
        bone=c.get("bone")
        if bone:
            required["gaze_rotation"]+=1
            if bone not in p.q:
                missing.add(kind+"："+bone)
                continue
            # Re-express evaluated local rotation about the rest axes. Compare
            # all three dimensions including off-axis or wrong-sign movement.
            relative=r.rot[bone] @ p.q[bone] @ r.rot[bone].inverted()
            err=relative.rotation_difference(Quaternion(r.up,target))
            degrees=math.degrees(min(err.angle,math.tau-err.angle))
            audit.record("gaze_rotation",f,bone,degrees,1.,"deg",target_rad=target)
        else:
            required["face_shape"]+=1
            obj=bpy.context.scene.objects.get(c["mesh"])
            keys=obj.data.shape_keys if obj and obj.type=="MESH" and obj.find_armature()==r.obj else None
            key=keys.evaluated_get(graph).key_blocks.get(c["shape"]) if keys else None
            if not key or key.mute:
                missing.add(kind+"："+c["mesh"]+"/"+c["shape"])
                continue
            audit.record("face_shape",f,obj.name,abs(key.value-target),.02,"weight",component=c["shape"],
                         actual=key.value,target=target)
