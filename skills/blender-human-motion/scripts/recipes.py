"""Public data contract and append-only personal motion library. No bpy imports."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata
import uuid

FORMAT="motion-recipe/1"
BUILTIN=Path(__file__).resolve().parents[1]/"motions"/"recipes"
MAX_BYTES=8_000_000
SIDES=("L","R")
TRACKS={"body":11,"arm.L":8,"arm.R":8,"leg.L":11,"leg.R":11}
ROLES={f"{k}.{s}" for k in ("hand","foot","shin") for s in SIDES}
FIELDS={"format","name","words","seconds","source","author","license","intent","start","end","tempo",
        "profiles","camera","stage","height","leg_length_y","standing","braces","plants","anchors","rate",
        "tracks","contacts","objects","rests","sequence","recording","style","phases","revision","parent","emotion"}

def require(ok,msg):
    if not ok:raise ValueError("動作定義を確認してください。"+msg)

def object_keys(record,allowed,mandatory=()):
    require(isinstance(record,dict) and not set(record)-set(allowed) and set(mandatory)<=set(record),
            f"項目 {sorted(allowed)}")

def number(x,lo=-2000,hi=2000):
    require(type(x) in (float,int) and math.isfinite(x) and lo<=x<=hi, f"数値は {lo}～{hi}")
    return x

def array(seq,lo=1,hi=128):
    require(isinstance(seq,list) and lo<=len(seq)<=hi,f"配列の長さは {lo}～{hi}")
    return seq

def vector(v,n=3,limit=50):
    for x in array(v,n,n):number(x,-limit,limit)
    return v

def string(x,n=120):
    require(isinstance(x,str) and x.strip() and len(x)<=n and x.isprintable(),"空欄・長すぎる名前・制御文字")
    return x

def rows(values,n,duration,limit=2000):
    last=-1
    for row in array(values,1,2401):
        vector(row,n,limit)
        require(last<row[0]<=duration and row[0]>=0,"時刻は秒単位で昇順")
        last=row[0]

def validate(data):
    object_keys(data,FIELDS,("format","name"))
    require(data["format"]==FORMAT,"未対応の形式")
    string(data["name"],80)
    require(not any(x in data["name"] for x in ('/','\\')),"動作名にパスは使えません")
    for k in ("source","author","license","intent","start","end","revision","parent","emotion"):
        if k in data:string(data[k],500)
    for word in array(data.get("words",[]),0,32):string(word,300)
    if "sequence" in data or "recording" in data:
        object_keys(data,{"name","format","words","author","license","source","intent","start","end","revision","parent",
                          "sequence" if "sequence" in data else "recording"})
        if "sequence" in data:
            from intent import normalize,LIBRARY
            seq=normalize({"sequence":data["sequence"]})
            require(all(item["motion"] in LIBRARY for item in seq),"組み合わせには標準動作を指定")
        else:
            require(isinstance(data["recording"],str) and len(data["recording"])<MAX_BYTES,"録画形式")
            blob=base64.b64decode(data["recording"],validate=True)
            require(blob.startswith(b'\x1f\x8b'),"録画は .hmotion.gz")
        return data
    duration=number(data.get("seconds"),.2,60)
    number(data.get("tempo",1),.25,3)
    number(data.get("style",1),.5,1.5)
    require(data.get("rate",60) in (60,120),"rate")
    require(data.get("stage","plain") in ("bed","plain"),"stage")
    number(data.get("height",0),0,2)
    if "camera" in data:
        v=vector(data["camera"],5)
        number(v[2],.1,20)
        number(v[3],-1,1)
    if "phases" in data:
        for row in array(data["phases"]):
            array(row,2,2)
            number(row[0],0,duration)
            string(row[1])
    if "standing" in data:
        rows(data["standing"],3,duration)
    if "leg_length_y" in data:require(type(data["leg_length_y"]) is bool,"leg_length_y")
    if "profiles" in data:
        for profile in array(data["profiles"],1,2):
            object_keys(profile,TRACKS)
            for k,v in profile.items():
                rows(v,5 if k.startswith("leg.") and "anchors" in data else TRACKS[k],duration)
    for brace in array(data.get("braces",[]),0,12):
        object_keys(brace,("side","times","point","pole","palm","alternate"),("side","times","point","pole","palm"))
        require(brace["side"] in SIDES,"brace.side")
        a,b,c,d=vector(brace["times"],4,60)
        require(0<=a<b<=c<d<=duration,"brace.times")
        vector(brace["point"])
        vector(brace["pole"])
        vector(brace["palm"],2,720)
        if "alternate" in brace:vector(brace["alternate"],3,720)
    if "anchors" in data:
        last=-1
        for row in array(data["anchors"]):
            a,b,which,y,z,alt=array(row,6,6)
            require(which in ("feet","hands") and last<number(a,0,duration)<number(b,0,duration),"支持順")
            vector([y,z,alt])
            last=b
        require(data["anchors"][0][0]==0 and last==duration,"空中区間の前後に支持が必要")
    plants=data.get("plants",{})
    object_keys(plants,SIDES)
    for intervals in plants.values():
        for i in array(intervals,0):
            a,b=vector(i,2,60)
            require(0<=a<=b<=duration,"足の接地時間")
    objects=data.get("objects",{})
    require(isinstance(objects,dict) and len(objects)<=16,"対象物の数")
    for name,item in objects.items():
        string(name,48)
        object_keys(item,("size","path","color","bind"),("size","path"))
        for n in vector(item["size"]):number(n,.001,10)
        if "bind" in item:string(item["bind"],60)
        if "color" in item:
            for n in vector(item["color"]):number(n,0,1)
        rows(item["path"],4,duration,60)
    if "rests" in data:
        from box_rest import validate as validate_rests
        validate_rests(data["rests"],duration=duration,names=objects)
    tracks=data.get("tracks",{})
    object_keys(tracks,ROLES)
    for role,tr in tracks.items():
        object_keys(tr,("path","pole","alternate_pole","elbow_swivel","palm","aim","bearing","offset","space","grip","fade","tolerance_mm","blend_path","relax_fingers"),("path",))
        rows(tr["path"],4,duration,60)
        if not role.startswith("hand."):
            require(not set(tr).intersection(("palm","aim","grip")),"手の向きと握りは手首の軌道だけに指定できます")
        if role.startswith("shin."):require("pole" not in tr,"膝の軌道は直接指定します")
        if "bearing" in tr:
            require(role.startswith("hand.") and "palm" in tr and "aim" not in tr and
                    sum(x*x for x in vector(tr["bearing"]))>1e-8 and
                    any(c.get("part")==role and c.get("pad")=="palm" for c in data.get("contacts",[]) if isinstance(c,dict)),
                    "bearing は掌支持のときの手の長軸です")
        if "palm" in tr and "aim" in tr:
            a,b=vector(tr["palm"]),vector(tr["aim"])
            require(sum((a[i]*b[(i+1)%3]-b[i]*a[(i+1)%3])**2 for i in range(3))>1e-8,"指と手のひらが平行です")
        if "space" in tr:require(string(tr["space"]) in objects,"相対座標の対象物がありません")
        if "elbow_swivel" in tr:
            require(role.startswith("hand."),"elbow_swivel は手の軌道に指定してください")
            keys=tr["elbow_swivel"]
            rows(keys,2,duration,180)
            require(all(abs(u[1]-v[1])<180 for u,v in zip(keys,keys[1:])),
                    "肘の回転方向が曖昧です。途中の角度を追加してください")
        if "alternate_pole" in tr:
            require(role.startswith("hand.") and "pole" in tr,"別体格の肘方向には標準の肘方向も必要です")
        for k in ("pole","alternate_pole","palm","aim"):
            if k in tr:require(sum(x*x for x in vector(tr[k]))>1e-8,"方向がゼロ")
        if "offset" in tr:vector(tr["offset"])
        number(tr.get("grip",.18),0,1)
        number(tr.get("tolerance_mm",10),.5,50)
        if "fade" in tr:vector(tr["fade"],2,60)
        for v in tr.get("fade",[]):number(v,0,duration)
        if "blend_path" in tr:
            require(type(tr["blend_path"]) is bool,"blend_path は真偽値で指定してください")
            if tr["blend_path"]:
                require(role.startswith("hand.") and len(tr["path"])>=2 and any(tr.get("fade",[])),
                        "blend_path には手の軌道2点以上と正の移行時間が必要です")
                start,end=tr["path"][0][0],tr["path"][-1][0]
                fade_in,fade_out=tr["fade"]
                require(fade_in<=start+1e-8 and end+fade_out<=duration+1e-8,"移行区間を演技時間内に収めてください")
    box_hands=set()
    for c in array(data.get("contacts",[]),0,96):
        object_keys(c,("part","from","to","normal","point","object","tolerance_mm","lock","fit_mm","grasp","pad"),("part","from","to","normal","point"))
        require(c["part"] in ROLES,"接触部位")
        require(number(c["from"],0,duration)<=number(c["to"],0,duration),"接触時間")
        vector(c["point"])
        require(sum(x*x for x in vector(c["normal"]))>1e-8,"接触面の法線がゼロ")
        if "object" in c:require(string(c["object"]) in objects,"接触対象がありません")
        number(c.get("tolerance_mm",6),.5,50)
        if number(c.get("fit_mm",0),0,60):require(c["part"] in tracks,"自動接触合わせには対象の軌道が必要です")
        require(type(c.get("lock",True)) is bool,"lock")
        if "pad" in c:
            require(c["pad"] in ("palm","thumb","digits") and c["part"].startswith("hand.") and "grasp" not in c,
                    "pad は手の接触部位 palm / thumb / digits です")
            if c["pad"]=="palm" and c.get("fit_mm"):
                tr=tracks[c["part"]]
                require("palm" in tr and ("bearing" in tr or "aim" in tr) and sum(a*b for a,b in zip(tr["palm"],c["normal"]))<0,
                        "掌合わせには面に向かう palm と指の aim が必要です")
        if "grasp" in c:
            role=c["part"]
            name=c.get("object")
            require(c["grasp"]=="box-side" and role.startswith("hand.") and c.get("fit_mm") and
                    name in objects and "bind" not in objects[name] and c.get("lock",True),
                    "box-side は生成した箱に対する固定接触と fit_mm が必要です")
            tr=tracks[role]
            d=1 if role=="hand.L" else -1
            require(tr.get("space")==name and tr.get("palm")==[-d,0,0] and c["normal"]==[d,0,0] and
                    c["point"]==[objects[name]["size"][0]*d/2,0,0] and not {"grip","aim","offset"}.intersection(tr),
                    "箱の左右の側面中央・内向きの手のひらを指定し、指の向きと握りは自動にします")
            require(tr["path"][0][0]<=c["from"]<c["to"]<=tr["path"][-1][0] and
                    sum(e.get("part")==role for e in data["contacts"] if isinstance(e,dict))==1,
                    "箱を持つ手ごとに軌道内で接触区間を1つ指定します")
            a,b=c["from"],c["to"]
            hold=[row for row in tr["path"] if a<=row[0]<=b]
            require(hold and hold[0][0]==a and hold[-1][0]==b and all(row[1:]==hold[0][1:] for row in hold),
                    "握り始めと終わりに同じ箱相対位置のキーを置き、保持中は固定します")
            path=objects[name]["path"]
            require(all(a<=p[0] and q[0]<=b for p,q in zip(path,path[1:]) if p[1:]!=q[1:]),
                    "箱の移動を両手の保持区間に収めます")
            box_hands.add((role,name,a,b))
    for role,tr in tracks.items():
        if "relax_fingers" in tr:
            require((type(tr["relax_fingers"]) is bool or tr["relax_fingers"] in ("unfurl","gradual","soft"))
                    and any(entry[0]==role for entry in box_hands),
                    "relax_fingers は箱の側面をつかむ手に真偽値、unfurl、gradual、soft のいずれかで指定してください")
    for role,name,a,b in box_hands:
        require(("hand.L" if role=="hand.R" else "hand.R",name,a,b) in box_hands,
                "箱の左右を同じ区間に両手で持ちます")
    require(tracks or data.get("profiles"),"軌道または姿勢を指定")
    return data

def encoded(doc):
    return json.dumps(doc,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()

def decode(blob):
    require(len(blob)<=MAX_BYTES,"ファイルが大きすぎます")
    def unique(pairs):
        obj=dict(pairs)
        require(len(obj)==len(pairs),"重複キー")
        return obj
    def bad(_):raise ValueError("数値を確認してください")
    try:return validate(json.loads(blob.decode("utf-8-sig"),object_pairs_hook=unique,parse_constant=bad))
    except (TypeError,RecursionError,OverflowError) as ex:raise ValueError("動作データの型または深さを確認してください") from ex

def read(path):
    with Path(path).open("rb") as f:return decode(f.read(MAX_BYTES+1))

def signature(doc):
    return hashlib.sha256(encoded(doc)).hexdigest()

def folder(root=None):
    return Path(root or os.environ.get("HM_LIBRARY") or Path.home()/".blender-human-motion"/"library").expanduser().resolve()

def canonical(text):
    return unicodedata.normalize("NFKC",text).strip().casefold().rstrip("。! ")

def labels(doc):
    return {canonical(s) for s in [doc["name"],*doc.get("words",[])]}

def write_new(path,blob):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file:file.write(blob)

def lookup(root,token):
    require(isinstance(token,str) and re.fullmatch(r"[0-9a-f]{64}",token),"識別子")
    doc=read(folder(root)/"items"/(token+".hmotion.json"))
    require(token==signature(doc),"ファイルの内容が変わっています")
    return doc

def events(root):
    here=folder(root)/"history"
    for file in sorted(here.glob("*.json")):
        yield json.loads(file.read_text("utf8"))

def add(doc,root=None,shared=False):
    blob=encoded(validate(doc))
    require(len(blob)<=MAX_BYTES,"書き出しサイズ")
    token=signature(doc)
    file=folder(root)/"items"/(token+".hmotion.json")
    if file.exists():lookup(root,token)
    else:write_new(file,blob)
    tag=folder(root)/("shared" if shared else "drafts")/token
    if not tag.exists():write_new(tag,b"")
    return token

def catalog(root=None,approved_only=False):
    directory=folder(root)
    active={}
    for event in events(root):active[canonical(event["name"])]=event["id"]
    stock=set()
    for file in sorted(BUILTIN.glob("*.json")):
        doc=read(file)
        token=signature(doc)
        stock.add(token)
        yield "standard",token,doc
    tokens=set(active.values()) if approved_only else {f.stem.split('.')[0] for f in (directory/"items").glob("*.hmotion.json")}
    for token in sorted(tokens-stock):
        doc=lookup(root,token)
        status="personal" if token in active.values() else "shared" if (directory/"shared"/token).is_file() else "draft"
        yield status,token,doc

def resolve(text,root=None):
    key=canonical(re.sub(r"^(?:(?:男性|女性)型?の)?白い人形(?:[（(]?(?:男性|女性)型?[）)]?)?[がはでに]?[、, ]*", "",text.strip()))
    matches=[doc for _,_,doc in catalog(root,True) if key in labels(doc)]
    require(len(matches)<=1,"同じ名前の候補が複数あります")
    if matches:return matches[0]
    # Personal adoptions remain authoritative. These examples are usable
    # immediately in a clean installation, without changing library state.
    for path in sorted((BUILTIN.parent/"examples").glob("*.json")):
        example=read(path)
        if key in labels(example):return example
    return None

def adopt(root,token,replace=False):
    import time
    from intent import LIBRARY
    doc=lookup(root,token)
    keys=labels(doc)
    require(all(keys),"空の呼び出し語です")
    reserved={canonical(w) for k,d in LIBRARY.items() for w in [k,*d["words"]]}
    require(not (keys & reserved),"標準の動作名と重なります")
    for status,other,registered in catalog(root,True):
        overlap=labels(registered)&keys
        if status=="standard":require(not overlap,"同梱の動作名と重なります")
        if not overlap or token==other:continue
        require(status=="personal" and replace and canonical(registered["name"])==canonical(doc["name"]),
                "別名にするか同名の個人版を明示的に更新してください")
    event=dict(id=token,name=doc["name"])
    write_new(folder(root)/"history"/(str(time.time_ns())+'-'+uuid.uuid4().hex+'.json'),encoded(event))
    return event

def capabilities():
    return dict(format=FORMAT,fields=sorted(FIELDS),roles=sorted(ROLES),units="seconds, body heights, left/forward/up",
        controls=TRACKS,example={"format":FORMAT,"name":"合図の例","seconds":2.5,
        "tracks":{"hand.R":{"path":[[.8,-.14,.17,.73],[1.6,-.18,.17,.83]],"fade":[.7,.8]}}},
        statuses=["standard","draft","shared","personal"],features=["position","palm","aim","pole","grip","object-relative","surface","box-side","pad","bearing","plants","blend_path","relax_fingers",
        "pair support","flight","sequence","recording","rests","elbow_swivel"],max_bytes=MAX_BYTES,network=False,execution="data only")

def get(root,token):
    for file in sorted(BUILTIN.glob("*.json"))+sorted((BUILTIN.parent/"examples").glob("*.json")):
        doc=read(file)
        if token==signature(doc):return doc
    return lookup(root,token)


def inventory(root):
    from intent import LIBRARY,GRASPS
    rows=[dict(name=k,words=v["words"],kind="primitive",status="standard",id=None) for k,v in LIBRARY.items()]
    rows.extend(dict(name=k,words=list(v),kind="primitive",status="standard",id=None) for k,v in GRASPS.items())
    for status,token,doc in catalog(root):
        kind=next((key for key in ("sequence","recording") if key in doc),"curves")
        row={k:doc[k] for k in ("name","words","intent","revision","parent","source","license","author") if k in doc}
        last=sorted((folder(root)/"checks"/token).glob("*.json"))
        row.update(status=status,id=token,kind=kind,check=json.loads(last[-1].read_text("utf8")) if last else None)
        rows.append(row)
    seen={r["id"] for r in rows}
    for file in sorted((BUILTIN.parent/"examples").glob("*.json")):
        doc=read(file)
        token=signature(doc)
        if token not in seen:
            rows.append(dict(name=doc["name"],words=doc.get("words",[]),status="standard",
                             kind="curves",id=token,check=None))
    return rows


def remember(root,token,result):
    import time
    write_new(folder(root)/"checks"/token/(str(time.time_ns())+'-'+uuid.uuid4().hex+'.json'),encoded(result))


def check_recording(doc):
    if "recording" in doc:
        import tempfile
        from archive import read_recording
        with tempfile.TemporaryDirectory() as tmp:
            clip=Path(tmp)/"track.gz"
            clip.write_bytes(base64.b64decode(doc["recording"],validate=True))
            read_recording(clip)
    return doc
