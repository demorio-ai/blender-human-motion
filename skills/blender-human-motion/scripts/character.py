"""Offline actor contract. File hints may add restrictions, never drop an Action's axes."""
from pathlib import Path

KINDS=("auto","realistic","anime","stylized")
OPTIONS={"held_items","grip_slots","body_type","character_limits","require_character_limits","floor_z","com_landmarks"}
LANDMARK_LINKS={"neck":"chest","middle1.L":"hand.L","middle1.R":"hand.R"}


def check_markers(r,markers):
    """Only fill missing mass endpoints. No bone is mapped or added."""
    for role,t in markers.items():
        base=LANDMARK_LINKS[role]
        if role in r.names or role in r.ambiguous or base not in r.names:
            raise ValueError("重心計算の目印は不足部位のみ指定できます "+role+" / "+base)
        b=r.obj.data.bones[r.names[base]]
        if b.length<1.e-6:
            raise ValueError("重心計算の基準骨の長さを確認してください "+base)
        if role=="neck":
            if "head" not in r.names or "hips" not in r.names:
                raise ValueError("重心計算の頭と骨盤の対応を確認してください")
            head=r.obj.data.bones[r.names["head"]]
            span=head.head_local-b.head_local
            mark=b.head_local.lerp(b.tail_local,t)-b.head_local
            if (b not in head.parent_recursive or mark.dot(r.up)<=0 or
                    mark.dot(r.up)>span.dot(r.up)+1.e-6):
                raise ValueError("胸と頭の間に首の目印を指定してください")
    return markers


def validate(options):
    from body_profile import validate_limits
    if "held_items" in options:
        held=options["held_items"]
        if (not isinstance(held,dict) or not held or set(held)-{"L","R"}
                or any(not isinstance(v,str) or not v.strip() for v in held.values())
                or len(set(held.values()))!=len(held)):
            raise ValueError("held_items は左右 L / R ごとに異なる手持ち品の名前を指定してください")
    if "grip_slots" in options:
        slots=options["grip_slots"]
        if (not isinstance(slots,dict) or len(slots)!=1 or slots.keys()!=options.get("held_items",{}).keys()
                or any(not isinstance(v,str) or not v.strip() for v in slots.values())):
            raise ValueError("grip_slots は手持ち品1点と同じ側の小物専用ボーン名を指定してください")
    if "com_landmarks" in options:
        marks=options["com_landmarks"]
        if (not isinstance(marks,dict) or not marks or set(marks)-LANDMARK_LINKS.keys()
                or any(type(t) not in (int,float) or not 0<t<=1 for t in marks.values())):
            raise ValueError("重心計算の目印には neck、middle1.L、middle1.R と0を超え1以下の位置を指定してください")
    if options.get("body_type","auto") not in KINDS:
        raise ValueError("body_type は auto / realistic / anime / stylized のいずれかです")
    if "character_limits" in options:validate_limits(options["character_limits"])
    if "require_character_limits" in options and type(options["require_character_limits"]) is not bool:
        raise ValueError("require_character_limits は真偽値です")
    if "floor_z" in options:
        floor=options["floor_z"]
        if type(floor) not in (int,float) or not -100000<=floor<=100000:
            raise ValueError("床の高さを確認してください")
    return options


def merge(base,extra):
    a,b=validate(base),validate(extra)
    result={**a,**b}
    if "held_items" in a and b.get("held_items",a["held_items"])!=a["held_items"]:
        raise ValueError("保存した手持ち品と追加指定が一致しません")
    if "grip_slots" in a and b.get("grip_slots",a["grip_slots"])!=a["grip_slots"]:
        raise ValueError("保存した小物専用ボーンと追加指定が一致しません")
    if "com_landmarks" in a:
        marks=a["com_landmarks"]
        extra=b.get("com_landmarks",{})
        if any(k in marks and marks[k]!=t for k,t in extra.items()):
            raise ValueError("保存した重心計算の目印と追加指定が一致しません")
        result["com_landmarks"]={**marks,**extra}
    limits={**a.get("character_limits",{})}
    for k,(lo,hi) in b.get("character_limits",{}).items():
        old=limits.get(k,[-180,180])
        limits[k]=[max(lo,old[0]),min(hi,old[1])]
        if limits[k][0]>=limits[k][1]:
            raise ValueError("作品と追加指定で可動域が一致しません "+k)
    if limits:result["character_limits"]=limits
    if a.get("require_character_limits"):result["require_character_limits"]=True
    if b.get("body_type","auto")=="auto" and "body_type" in a:result["body_type"]=a["body_type"]
    return result


def external(path,options,read_json):
    p=Path(path).with_suffix(".motion.json")
    if not p.exists():return options
    data=read_json(p)
    if not isinstance(data,dict) or set(data)-OPTIONS or not data:
        raise ValueError("人物設定ファイルの項目を確認してください "+p.name)
    return merge(data,options)


def resolve(authored,options):
    if authored is None:authored={}
    if not isinstance(authored,dict):raise ValueError("Action の体格情報が破損しています")
    base={k:authored[k] for k in OPTIONS-{"character_limits"} if k in authored}
    if "limits" in authored:base["character_limits"]=authored["limits"]
    axes=authored.get("required_axes",[])
    if (not isinstance(axes,list) or not all(isinstance(k,str) for k in axes)
            or set(axes)-set(base.get("character_limits",{}))
            or authored.get("limit_scope")=="character" and not base.get("character_limits")):
        raise ValueError("保存済みの個別可動域が欠落しています。生成元の人物設定を確認してください")
    result=merge(base,options)
    if result.get("require_character_limits") and not result.get("character_limits"):
        raise ValueError("作品の可動域が必要です。人物設定JSONで character_limits を指定してください")
    return result


def store(target,options,profile):
    target.update(body_type=profile["policy"]["requested"],
                  resolved_type=profile["policy"]["type"],
                  limit_scope="character" if options.get("character_limits") else "standard_only")
    if "floor_z" in options:target["floor_z"]=options["floor_z"]
    if "held_items" in options:target["held_items"]=dict(options["held_items"])
    if "grip_slots" in options:target["grip_slots"]=dict(options["grip_slots"])
    if "com_landmarks" in options:target["com_landmarks"]=dict(options["com_landmarks"])
    if options.get("character_limits"):
        target["limits"]=options["character_limits"]
        target["required_axes"]=sorted(options["character_limits"])
    if options.get("require_character_limits"):target["require_character_limits"]=True


def policy(profile,requested="auto"):
    # Shape bands are display/animation conventions, never anatomical diagnoses.
    validate({"body_type":requested})
    heads=profile.get("head_units")
    if requested!="auto":kind=requested
    elif not heads:kind="unclassified"
    elif heads<4.5:kind="stylized"
    elif heads<6.5:kind="anime"
    else:kind="realistic"
    # Bound every tolerance also by measurements. No category can relax joint limits.
    step,reach,margin,sway={"realistic":(.49,.996,1.,1.),"anime":(.475,.994,.93,.95),
                            "stylized":(.47,.993,.90,.90),"unclassified":(.49,.996,1.,1.)}[kind]
    return dict(type=kind,requested=requested,source="override" if requested!="auto" else
                "outline_estimate" if heads else "unknown",step_ratio=step,leg_extension=reach,
                support_factor=margin,sway_factor=sway)
