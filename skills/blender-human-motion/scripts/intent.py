import json
import math
from pathlib import Path
import re
import unicodedata

HOME = Path(__file__).resolve().parents[1]
LIBRARY = json.loads((HOME/"motions/library.json").read_text("utf8"))
ANATOMY = json.loads((HOME/"anatomy/joints.json").read_text("utf8"))
# Keep the original public 35-entry catalog stable for existing callers.
STUDIES={item["name"]:tuple(item["words"]) for item in
         (json.loads(p.read_text("utf8")) for p in sorted((HOME/"motions/recipes").glob("*.json")))}
GRASPS = {
    'phone_grip':('スマホを持つ','スマートフォンを持つ','スマホを掴む','スマホを持ち上げる','スマホを持つ手','スマートフォンを持つ手','hold a phone'),
    'pen_grip':('ペンを握る','ペンを持つ','ペンを握る手','ペンを手に取る','hold a pen'),
    'kitchen_prep':('包丁を握る','包丁を握る手','包丁を持つ','包丁を持って手を添える','包丁を掴んでいる手と添えている手','包丁で何かを切ろうとしている時の包丁を掴んでいる手と添えている手','包丁を構える','包丁で切る準備','包丁で野菜を切る準備','包丁を握って食材に手を添える','prepare to slice'),
}
PERFORMANCES = ("neutral", "powerful", "fluid")
OFFER_EXAMPLE = "楽に立って、斜め前の相手に「どうぞ」と右手を差し出す。返事を一拍待って、手を下ろし、元の立ち姿に戻る。"
ACTOR_WORDS = {"female":r"女性|女の人|\b(?:female|woman|women)\b",
               "male":r"男性|男の人|\b(?:male|man|men)\b"}


def bundled_actor(text, selection=None):
    if selection: return selection
    words = unicodedata.normalize("NFKC",text or "").casefold()
    found=[key for key,pattern in ACTOR_WORDS.items() if re.search(pattern,words)]
    if len(found)>1:
        raise ValueError("同梱モデルを1体選んでください。2人を比べる場合は別々に生成できます")
    body = found[0] if found else "male"
    return "white-"+body if "白い人形" in words else body

DELIVERY_WORDS = re.compile(
    r"(?:男性の|女性の)?(?P<amount>少し|やや|ほんのり|slightly\s+)?"
    r"(?:(?P<power>(?:力強|力づよ|たくまし)(?:い|く|さ(?:で)?)|\b(?:powerful(?:ly)?|forceful(?:ly)?)\b)"
    r"|(?P<flow>(?:しなやか|伸びやか)(?:に|な|さ(?:で)?)?|\b(?:fluid(?:ly)?|supple|graceful(?:ly)?)\b))"
)


PAUSE = re.compile(r"(?:返事を)?(?P<body>全身を)?(?:(?P<duration>\d+(?:\.\d+)?)秒(?:間)?|ひと呼吸|一呼吸|ひと拍|一拍|1拍)"
                   r"(?:だけ)?(?:待って|待ち|待つ|おいて|置いて|おき|置き|ためらって|ためらう|ためらい|"
                   r"(?P<still>(?:全身を)?(?:止めて|止める|静止して|静止する|固定して)))(?:から)?")
RECOVER = re.compile(r"(?:(?P<side>[左右])?(?:手|腕)を)?(?:下ろす|下ろし|下ろして|おろす|引く|引いて|戻す)"
                     r"|(?:元の|もとの)(?:立ち姿|姿勢|位置)に(?:戻る|戻す|もどる)")
JOIN = re.compile(r"(?:→|それから|その後|次に|[。、,！!]|\bthen\b)")
PREFIX = re.compile(r"(?:(?:男性|女性|女の人|男の人)(?:モデル)?[がはで]?|力強く|しなやかに|"
                    r"左手で|右手で|ゆっくり|素早く|静かに|楽に|斜め前の相手に|相手に|\s)+")


def _clauses(text):
    # Preserve the verb in 立ってから/座ってから and treat a pause as a timed
    # modifier of the reach. Do not turn ひと呼吸おいて into a breathing clip.
    text = re.sub(r"歩き(?:出し|だし)て[、, ]*(?=[二2]歩)", "", text)
    text = re.sub(r"歩き(?:出し|だし)て", "歩いて", text)
    text = re.sub(r"[二2]歩(?:進んで|進み|歩いて|歩き)(?:から)?[、, ]*止ま", "二歩歩く→止ま", text)
    text = re.sub(r"(?<=[てで])から", "→", text)
    text = re.sub(r"(?:(?<=座って)|(?<=歩いて)|(?<=止まって)|(?<=走って)|(?<=差し出して))(?=[^、。→\s])(?!(?:ください|下さい|ほしい|欲しい))","→",text)
    text = re.sub(r"(?<=差し出して)(?=[左右]?(?:手|腕)を(?:下ろ|戻))", "→", text)
    text = re.sub(r"(?:途中で)?"+PAUSE.pattern, lambda m:"、"+m[0]+"、",text)
    text = re.sub(r"、(?=(?:肘|ひじ)を?)"," ",text)
    prefix = ""
    parts = [s.strip() for s in JOIN.split(text) if s.strip()]
    for i,s in enumerate(parts):
        s = s.strip()
        if not s: continue
        if PREFIX.fullmatch(s) and i+1<len(parts):
            prefix += s
            continue
        yield prefix+s
        prefix = ""
    if prefix: yield prefix


def from_text(text):
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = re.sub(r"^(?:(?:男性|女性)型?の)?白い人形(?:[（(]?(?:男性|女性)型?[）)]?)?[がはでに]?[、, ]*", "", text)
    if re.search(r"(?:^|→)\s*(?:→|$)|(?:し|さ|け|ら|か)ない(?:で|こと|[、。]|$)|禁止|don't |do not |without ",text):
        raise ValueError("空の動作や否定を含みます。実行する動作を順に指定してください")
    from acting import ratio_and_text
    heads,text=ratio_and_text(text)
    if heads is not None:
        result=from_text(text)
        result["sequence"][0]["heads"]=heads
        return result
    grip=re.fullmatch(r"(?:(?:男性|女性)(?:が|の)?)?(?:(?P<side>[左右])手で|(?P<en>left|right) )?(?P<action>.+?)",text.rstrip("。! "))
    if grip:
        for key,words in GRASPS.items():
            if grip["action"] in (key,*words):
                side="L" if grip["side"]=="左" or grip["en"]=="left" else "R"
                return {"sequence":[{"motion":key,"side":side}]}
    if re.search(r"スマホ|スマートフォン|包丁|ペンを",text):
        raise ValueError("手元の動作は『スマホを持つ』『ペンを握る』『包丁で野菜を切る準備』を単独で指定してください")
    for name,words in STUDIES.items():
        if text.rstrip("。! ") in (*words,name):
            return {"sequence":[{"motion":name}]}
    if re.search(r"あぐら|胡坐|ベッド|バク転|バック転|バク宙|後方倒立回転|bed_up|floor_rise|handspring",text):
        raise ValueError("特殊な支持の演技は単独の定型文で指定してください。バク宙には未対応です")
    clauses = list(_clauses(text))
    sequence = []
    before = None
    for position,part in enumerate(clauses):
        counted=re.fullmatch(r"(.*?)[2二]歩(?:進む|進んで|進み|歩く|歩いて|歩き)",part)
        if counted:
            part=counted[1]+"歩く"
        if re.search(r"(?:\d+|[一三四五六七八九十])歩",part):
            raise ValueError("歩数の指定は「二歩進んで止まる」に対応しています")
        turn_to=re.fullmatch(r"止まりながら(斜め前の)?相手(?:の方)?を向(?:き|いて|く)",part)
        if turn_to:
            if (not sequence or sequence[-1].get("steps")!=2 or position+1>=len(clauses)
                    or not re.search(r"手を.*差し出",clauses[position+1])):
                raise ValueError("二歩進んで相手を向き、手を差し出す順に指定してください")
            if turn_to[1]:clauses[position+1]="斜め前の相手に"+clauses[position+1]
            part="止まる"
        pause = PAUSE.fullmatch(part.removeprefix("途中で"))
        if pause:
            duration = float(pause["duration"] or .6)
            if pause["body"] and not pause["still"]:
                raise ValueError("全身を止める場合は「全身を一拍止めて」と指定してください")
            mode = "still" if pause["still"] else "live"
            if "途中" in part or "ためら" in part:
                if before is not None: raise ValueError("ためらう動作を一つ選んでください")
                before = ("mid",duration,mode)
            elif not sequence and before is None:
                before = ("before",duration,mode)
            elif sequence and sequence[-1]["motion"] in ("palm_up","reach","point","sit") and "pause_at" not in sequence[-1]:
                sequence[-1].update(pause_at="hold",pause_seconds=duration,pause_mode=mode)
            else: raise ValueError("待つ前に座る、手を差し出す、伸ばす、指差す動作を指定してください")
            continue
        returning = RECOVER.fullmatch(re.sub(r"^(ゆっくり|そっと|素早く|びくっと)","",part))
        if returning:
            if not sequence: raise ValueError("戻す前の動作を指定してください")
            source = sequence[-1]
            if source.get("recover") and part.startswith(("元の","もとの")): continue
            if returning["side"] and ("L" if returning["side"]=="左" else "R")!=source["side"]:
                raise ValueError("差し出した手と下ろす手が違います")
            if before or not (LIBRARY[source.get("overlay",source["motion"])].get("hand") or
                              source["motion"] in ("weight","adjust","nod","tilt","squat")):
                raise ValueError("どの動作から姿勢を戻すか指定してください")
            item = {"motion":"stand","recover":"return","side":source["side"],"seconds":1.8}
            if "びくっと" in part: item["speed"]=2.5
            if "素早く" in part: item["speed"]=1.45
            if "ゆっくり" in part or "そっと" in part: item["speed"]=.65
        else:
            part=re.sub(r"座って$|座り$","座る",part)
            part=re.sub(r"止まって$|止まる$","立つ",part)
            if sequence and sequence[-1]["motion"]=="sit":
                part=re.sub(r"^立(?:つ|って)$","立ち上がる",part)
            part=re.sub(r"手を(?:相手に|相手の方に)?(?:差し出し|差し出して|差し出す)$","手を差し出す",part)
            item, = _parse([part])
            if before is not None:
                if item["motion"] not in ("palm_up","reach","point"): raise ValueError("ためらう手の動作を指定してください")
                item.update(pause_at=before[0],pause_seconds=before[1],pause_mode=before[2])
                before = None
            if "斜め前" in part:
                if item["motion"] not in ("palm_up","reach","point"): raise ValueError("相手へ向ける動作が不明です")
                item["recipient"]="diagonal"
        if counted:
            if item["motion"]!="walk":raise ValueError("二歩の対象は歩行です")
            item.update(steps=2,seconds=.95)
        if turn_to:item["seconds"]=.85
        sequence.append(item)
    if before is not None or not sequence: raise ValueError("動作が不足しています")
    return {"sequence":sequence}


def _parse(parts):
    sequence = []
    for part in parts:
        if any(x in part for x in ("禁止","しないで","しないこと","don't ","do not ","without ")):
            raise ValueError("否定の範囲を特定できません。希望する動作名と維持する拘束を指定してください")
        delivery = {}
        for term in DELIVERY_WORDS.finditer(part):
            choice = "powerful" if term["power"] else "fluid"
            if delivery and delivery["performance"] != choice:
                raise ValueError("同時に指定する演技の質は一つです。区間ごとに変える場合は「その後」で区切ってください")
            delivery = {"performance": choice, "performance_amount": .5 if term["amount"] else 1.0}
        part = DELIVERY_WORDS.sub("",part)
        part=re.sub(r"手を差し出(?:して|し)$","手を差し出す",part)
        pair = re.split(r"ながら|\bwhile\b",part,maxsplit=1)
        if len(pair)==2:
            a,b = (_parse([x])[0] for x in pair)
            if not LIBRARY[b["motion"]].get("hand") and LIBRARY[a["motion"]].get("hand"): a,b=b,a
            if LIBRARY[a["motion"]].get("hand") or not LIBRARY[b["motion"]].get("hand"): raise ValueError("同時動作は全身動作と上肢動作を組み合わせてください")
            a.update(overlay=b["motion"],side=b["side"],**delivery)
            if "elbow_offset_deg" in b: a["elbow_offset_deg"] = b["elbow_offset_deg"]
            sequence.append(a)
            continue
        elbow_terms = list(re.finditer(r"(?:肘|ひじ)を?\s*(?:少し|やや|軽く)?\s*(外|内)(?:側)?(?:に|へ)?|\belbow\s+(?:slightly\s+)?(outward|inward)\b",part))
        offsets = {1 if (term[1] or term[2]) in ("外","outward") else -1 for term in elbow_terms}
        if len(offsets)>1: raise ValueError("肘の内・外は各動作で一方を指定してください")
        for term in reversed(elbow_terms):
            part = part[:term.start()] + part[term.end():]
        spans = {(m.start(),m.end(),k) for k, spec in LIBRARY.items() for word in [k,*spec["words"]]
                 for m in re.finditer(r"\b"+re.escape(word)+r"\b" if word.isascii() else re.escape(word),part)}
        if spans and re.search(r"(?:飛び跳ね|跳ん|ジャンプ|踊|宙返り|寝転|蹴|回転して|ダンス|\b(?:dance|jump|flip|kick)\b)",part):
            raise ValueError("対応していない動作を含みます。動作を区切って指定してください")
        matches = [(b-a,k) for a,b,k in spans if not any(c<=a and b<=d and d-c>b-a for c,d,_ in spans)]
        if len({k for _,k in matches})>1:
            raise ValueError("複数の動作が重なっています。「→」か「ながら」で順序を指定してください")
        if not matches and delivery and re.fullmatch(
                r"(?:(?:女性|男性|女の人|男の人)(?:の)?(?:モデル)?(?:で|が|の|に)?)?"
                r"(?:動き|演技)?(?:を)?(?:見せて|見たい|見る)?[。！!\s]*",part.strip()):
            matches=[(0,"palm_up")]
        if not matches:
            raise ValueError("動作意図を特定できません。library で対応語を確認するか、JSONで指定してください")
        _, motion = max(matches)
        left = "左" in part or bool(re.search(r"\bleft\b",part))
        right = "右" in part or bool(re.search(r"\bright\b",part))
        if left and right:
            raise ValueError("左右で異なる指示はsequenceで指定してください")
        item = {"motion":motion,"side":"L" if left else "R",**delivery}
        if motion=="walk":
            from acting import parse
            item.update(parse(part))
        if offsets: item["elbow_offset_deg"] = offsets.pop()*8
        if any(s in part for s in ("ゆっくり","slow")): item["speed"] = .65
        if any(s in part for s in ("素早く","速く","quick","fast")): item["speed"] = 1.45
        if any(s in part for s in ("軽く","少し","gently")): item["intensity"] = .60
        if any(s in part for s in ("大きく","強く","strong")): item["intensity"] = 1.18
        duration = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒(?:間)?|seconds?\b)",part)
        rate = re.search(r"(\d+(?:\.\d+)?)\s*(?:倍速|x speed\b)",part)
        if duration: item["seconds"] = float(duration[1])
        if rate: item["speed"] = float(rate[1])
        for tag, terms in {"calm":("穏やか","calm"),"happy":("嬉し","うれし","happy"),
                           "tense":("緊張","tense"),"sad":("悲し","sad")}.items():
            if any(t in part for t in terms): item["emotion"] = tag
        sequence.append(item)
    return sequence


def number(value, lo, hi, name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f"{name} は {lo}～{hi} の有限値で指定してください")
    return value


def normalize(raw, performance=None, performance_amount=None):
    if not isinstance(raw,dict):
        raise ValueError("request must be an object")
    seq = raw.get("sequence",[raw])
    if "sequence" in raw and set(raw) != {"sequence"}:
        raise ValueError("sequenceのパラメーターは各動作の中に指定してください")
    if not isinstance(seq,list) or not 1<=len(seq)<=16:
        raise ValueError("sequence は1～16動作です")
    out = []
    for src in seq:
        if not isinstance(src,dict): raise ValueError("各動作はJSONオブジェクトで指定してください")
        item = dict(src)
        if isinstance(item.get("motion"),str) and item["motion"] in GRASPS:
            if (len(seq)!=1 or set(item)-{"motion","side","speed"} or performance is not None
                    or performance_amount is not None or item.setdefault("side","R") not in ("L","R")):
                raise ValueError("手元の動作は motion、side (R/L)、speed で単独指定してください")
            item["speed"]=number(item.get("speed",1),.5,1.5,"speed")
            return [item]
        if isinstance(item.get("motion"),str) and item["motion"] in STUDIES:
            if len(seq)!=1 or set(item)-{"motion","speed"} or performance is not None or performance_amount is not None:
                raise ValueError("追加の演技は motion と任意の speed で単独指定してください")
            if "speed" in item:number(item["speed"],.25,3,"speed")
            return [item]
        if performance is not None: item["performance"] = performance
        if performance_amount is not None: item["performance_amount"] = performance_amount
        valid = {"motion","side","speed","seconds","intensity","emotion","target_world","direction_world",
                 "palm_world","object","hold","overlay","contact","style","elbow_offset_deg","performance","performance_amount",
                 "movement_reference","pause_at","pause_seconds","pause_mode","recipient","recover","steps","scene","personality","heads"}
        if set(item)-valid: raise ValueError(f"未定義の入力 {sorted(set(item)-valid)}")
        if item.get("motion") not in LIBRARY: raise ValueError("未登録の動作です")
        if "heads" in item:
            if out:raise ValueError("頭身は列の最初の動作に指定してください")
            number(item["heads"],4.,8.,"heads")
        if "scene" in item or "personality" in item:
            if item["motion"]!="walk" or item.get("scene","商談") not in ("宮廷","商談") or item.get("personality","慎重") not in ("慎重","きびきび"):
                raise ValueError("歩行の場面は商談・宮廷、歩き方は慎重・きびきびに対応しています")
        if "steps" in item:
            if item["motion"]!="walk" or type(item["steps"])!=int or item["steps"]!=2:
                raise ValueError("歩数は walk に steps=2 を指定してください")
            item.setdefault("seconds",.95)
        if "pause_at" in item or "pause_seconds" in item or "pause_mode" in item:
            if item["motion"]=="sit" and item.get("pause_at")=="hold":
                # The chair clip ends when seated. No built-in hold to trim.
                if item.get("hold",0)!=0:
                    raise ValueError("座った後の待ち時間は pause_seconds だけで指定してください")
                item["hold"]=0.
            elif item.get("pause_at") not in ("before","mid","hold") or item["motion"] not in ("palm_up","point","reach"):
                raise ValueError("着座後の待ちは hold、手の動作は before / mid / hold で指定してください")
            item["pause_seconds"]=number(item.get("pause_seconds",.6),.1,20,"pause_seconds")
            if item.setdefault("pause_mode","live") not in ("still","live"):
                raise ValueError("pause_mode は live / still を指定してください")
        if "recipient" in item and (item["recipient"]!="diagonal" or item["motion"] not in ("palm_up","point","reach")):
            raise ValueError("recipient は手の動作に diagonal を指定してください")
        if "recover" in item and (item["recover"]!="return" or item["motion"]!="stand" or not out):
            raise ValueError("recover は前の動作に続く stand に指定してください")
        if item.get("movement_reference","auto") not in ("auto","captured","library"):
            raise ValueError("movement_reference は auto / captured / library から選んでください")
        if item.get("performance","neutral") not in PERFORMANCES:
            raise ValueError("performance は neutral / powerful / fluid から選んでください")
        if "performance_amount" in item:
            number(item["performance_amount"],0,1,"performance_amount")
            if "performance" not in item: raise ValueError("演技の強さと一緒にperformanceを指定してください")
        seconds = LIBRARY[item["motion"]].get("seconds",2.4)
        for key, default, lo, hi in (("speed",1,.2,4),("seconds",seconds,.2,20),("intensity",1,0,1.4),
                                     ("hold",.28,0,.8),("style",1,.5,1.5)):
            item[key] = number(item.get(key,default),lo,hi,key)
        item.setdefault("side","R")
        item.setdefault("emotion","neutral")
        if item["side"] not in ("L","R") or item["emotion"] not in ("neutral","calm","happy","sad","tense"):
            raise ValueError("side または emotion の値を確認してください")
        for key in ("target_world","direction_world","palm_world"):
            if key in item:
                v = item[key]
                if not isinstance(v,list) or len(v)!=3: raise ValueError(key+" requires xyz")
                for n in v: number(n,-100000,100000,key)
                if key!="target_world" and sum(n*n for n in v)<1e-12: raise ValueError(key+" is zero")
        if "object" in item and (not isinstance(item["object"],str) or not item["object"]): raise ValueError("object名を指定してください")
        if item.get("contact","auto") not in ("auto","both","left","right","none"): raise ValueError("contact が不明です")
        if "overlay" in item and (item["overlay"] not in LIBRARY or not LIBRARY[item["overlay"]].get("hand")):
            raise ValueError("overlay には上肢の動作を指定してください")
        if "elbow_offset_deg" in item:
            number(item["elbow_offset_deg"],-45,45,"elbow_offset_deg")
            if LIBRARY[item.get("overlay",item["motion"])].get("hand") not in ("palm_up","palm_down","point","reach"):
                raise ValueError("肘の内外指定は掌を返す・指差す・手を伸ばす動作に使えます")
        out.append(item)
    for i,item in enumerate(out):
        if item.get("steps") and (i+1==len(out) or out[i+1]["motion"]!="stand"):
            raise ValueError("二歩進む場合は、続けて「止まる」を指定してください")
    return out
