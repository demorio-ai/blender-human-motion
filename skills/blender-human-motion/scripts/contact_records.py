"""Read saved contact requirements before evaluating any interpolated samples.

Only the independent specification, current Action and explicit user constraints
are consulted. A surviving record can still be measured after the other one is
lost. Such a result is incomplete, even if the remaining geometry looks good.
"""
import json

SIDES=("L","R")
ROLES={name+"."+s for name in ("hand","foot","shin") for s in SIDES}
LAP={s:{"leg":s,"mm":5.} for s in SIDES}
PLAN_KEYS={"contact_plan","scene_props"}


def number(v,lo,hi):
    return type(v) in (int,float) and lo<=v<=hi


def vector(v):
    return isinstance(v,list) and len(v)==3 and all(number(x,-1e5,1e5) for x in v)


def named(v):
    return isinstance(v,str) and bool(v) and "\0" not in v


def names(items):
    return isinstance(items,list) and all(named(x) for x in items)


def valid_lap(cues):
    return (isinstance(cues,dict) and bool(cues) and set(cues)<=set(SIDES)
            and all(isinstance(c,dict) and set(c)=={"leg","mm"} and c["leg"] in SIDES
                    and number(c["mm"],.5,50) for c in cues.values()))


def valid_role(c):
    if not isinstance(c,dict) or not isinstance(c.get("role"),str) or c["role"] not in ROLES:
        return False
    obj=c.get("object")
    if obj is not None and not named(obj):return False
    if c.get("grasp") is not None:
        return (c["grasp"]=="box-side" and named(obj) and c["role"].startswith("hand.")
                and c.get("lock",True) is True and c.get("pad") is None)
    return c.get("pad") is None or (c["pad"] in ("palm","digits","thumb") and c["role"].startswith("hand."))


def valid_plane(c):
    return (valid_role(c) and "object" in c and type(c.get("lock")) is bool
            and number(c.get("mm"),.5,50) and all(vector(c.get(k)) for k in ("normal","world","center"))
            and sum(v*v for v in c["normal"])>1e-8)


def valid_plan(spec):
    if not isinstance(spec,dict) or set(spec)!=PLAN_KEYS or not names(spec["scene_props"]):return False
    plan=spec["contact_plan"]
    if not isinstance(plan,list) or not plan:return False
    grips=set()
    for c in plan:
        if not valid_role(c) or any(type(c.get(k)) is not int for k in ("first","last")):return False
        if "object" not in c or c["first"]>c["last"] or c["object"] is not None and c["object"] not in spec["scene_props"]:return False
        if "mm" in c and not number(c["mm"],.5,50):return False
        if "lock" in c and type(c["lock"]) is not bool:return False
        if "normal" in c and not vector(c["normal"]):return False
        if c.get("grasp"):grips.add((c["role"][-1],c["object"],c["first"],c["last"]))
    return all(("L" if s=="R" else "R",*interval) in grips for s,*interval in grips)


def decode(raw):
    try:return json.loads(raw)
    except (ValueError,TypeError,RecursionError):return None


def read_frames(source,missing):
    result={}
    if not isinstance(source,dict):
        missing.add("接触を調べるフレームの記録が不正です")
        return result
    for k,row in source.items():
        if not isinstance(k,str) or not k.isascii() or not k.removeprefix("-").isdigit() or len(k)>12 or k!=str(int(k)) or not isinstance(row,dict):
            missing.add("接触を調べるコマ番号か記録が不正です")
            continue
        frame=row.copy()
        if "lap_support" in row and not valid_lap(row["lap_support"]):
            missing.add("腿と手の側か距離指定が不正です")
            del frame["lap_support"]
        if "planes" in row:
            planes=row["planes"]
            if not isinstance(planes,dict) or not all(isinstance(j,str) and valid_plane(c) for j,c in planes.items()):
                missing.add("接触面の指定が不正です")
                frame["planes"]={j:c for j,c in planes.items() if isinstance(j,str) and valid_plane(c)} if isinstance(planes,dict) else {}
        result[k]=frame
    return result


def read_lap(meta,action,white,overrides,missing):
    frames=meta["frames"]
    authored={k:f["lap_support"] for k,f in frames.items() if f.get("lap_support")}
    seq=meta.get("sequence",[])
    transfer=white and seq and all(x.get("motion") in ("sit","rise") and x.get("object")=="Motion Chair"
             and not x.get("overlay") and not x.get("target_world")
             and x.get("contact","auto")==x.get("movement_reference","auto")=="auto" for x in seq)
    if not (authored or transfer or "hm_lap_spec" in action):return
    saved=decode(action.get("hm_lap_spec"))
    if not isinstance(saved,dict) or not saved or not all(k in frames and valid_lap(v) for k,v in saved.items()):
        missing.add("保存された腿と手の接触区間が欠落または不正です")
        saved={}
    if saved!=authored:missing.add("保存された腿と手の接触区間がActionの指示と一致しません")
    for k,cue in saved.items():frames[k]["lap_support"]=cue
    if transfer:
        expected={k:LAP for k,x in frames.items() if number(x.get("phase"),0.,1.) and
                  ((x.get("motion")=="sit" and x["phase"]>=1.-1e-8)
                   or (x.get("motion")=="rise" and x["phase"]<=1e-8))}
        if not expected or authored!=expected:missing.add("着座時に両方の腿と手を確認する区間・側・距離が一致しません")
    for k,x in overrides.items():
        prev=frames.get(k,{}).get("lap_support")
        if prev and "lap_support" in x:
            adjusted=x["lap_support"]
            if any(s not in adjusted or adjusted[s]["leg"]!=cue["leg"] or adjusted[s]["mm"]>cue["mm"] for s,cue in prev.items()):
                missing.add("追加の指定が腿と手の接触条件を取り消すか緩めています")
                del x["lap_support"]


def read_plan(meta,action,overrides,missing):
    frames=meta["frames"]
    if not names(meta.get("grasp_props",[])):
        missing.add("把持対象の記録が不正です")
        meta.pop("grasp_props")
    if not names(meta.get("scene_props",[])):
        missing.add("接触物の一覧が不正です")
        meta["scene_props"]=[]
    if not ("hm_contact_spec" in action or meta.get("box_grips")
            or meta.get("contact_plan",[])!=[] or meta.get("recipe") and any(x.get("planes") for x in frames.values())):
        return
    saved=decode(action.get("hm_contact_spec"))
    authored={k:meta.get(k) for k in PLAN_KEYS}
    if not valid_plan(saved):
        missing.add("保存された接触計画が欠落または不正です")
        if not valid_plan(authored):
            meta.pop("contact_plan",None)
            return
    else:
        if not valid_plan(authored) or saved!=authored:
            missing.add("保存された接触計画とActionのメタデータが不一致")
        meta.update(saved)
    # Old plans lack tolerance, lock and normal. They must still be constant
    # across the same contact. New plans bind each field independently.
    plan=meta["contact_plan"]
    rules={}
    for key,row in frames.items():
        planes=row.get("planes",{})
        for j,cue in planes.items():
            if not j.isascii() or not j.isdigit() or len(j)>8 or int(j)>=len(plan):
                missing.add("接触計画にない接触面があります")
                continue
            c=plan[int(j)]
            if not c["first"]<=int(key)<=c["last"]:
                missing.add("接触面が計画区間の外にあります "+j)
            fields={k:c.get(k,cue[k]) for k in ("mm","normal","lock")}
            if any(cue[k]!=v for k,v in rules.setdefault(j,fields).items()):
                missing.add("接触面の向き・固定・距離指定が変わっています "+j)
        extra=overrides.get(key,{})
        if planes and "planes" in extra and any(extra["planes"].get(j)!=v for j,v in planes.items()):
            missing.add("追加の指定が保存済みの接触面を変更しています")
            del extra["planes"]


def prepare(meta,action,white,constraints,missing):
    """Return private copies. Never alter the Action or the caller's constraints."""
    if not isinstance(meta,dict):
        missing.add("Actionのメタデータが不正です")
        meta={}
    action=action if action is not None else {}
    meta=dict(meta,frames=read_frames(meta.get("frames",{}),missing))
    overrides=read_frames(constraints.get("frames",{}),missing)
    if not isinstance(meta.get("sequence",[]),list) or any(not isinstance(x,dict) for x in meta.get("sequence",[])):
        missing.add("動作の指示が不正です")
        meta["sequence"]=[]
    if not names(meta.get("unknown",[])):
        missing.add("未確認項目の記録が不正です")
        meta["unknown"]=[]
    read_plan(meta,action,overrides,missing)
    read_lap(meta,action,white,overrides,missing)
    return meta,dict(constraints,frames=overrides)
