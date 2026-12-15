"""Offline, additive acting choices. These are animation directions, not demographic traits."""
import json
import math
from pathlib import Path
import re
import unicodedata

BOOK=json.loads((Path(__file__).resolve().parents[1]/"motions/acting.json").read_bytes())


def ratio_and_text(text):
    text=unicodedata.normalize("NFKC",text or "")
    pattern=r"(\d+(?:\.\d+)?|[四五六七八])\s*頭身(?:の|で)?"
    found=re.findall(pattern,text)
    if not found:
        if "頭身" in text:raise ValueError("頭身は4〜8の数値で指定してください")
        return None,text
    if len(found)!=1:raise ValueError("1体の頭身を指定してください")
    n=float(found[0].translate(str.maketrans("四五六七八","45678")))
    if not 4<=n<=8:raise ValueError("この白い人形で試せるのは4〜8頭身です")
    return n,re.sub(pattern,"",text).strip()


def parse(text):
    out={}
    business=any(w in text for w in ("商談","ビジネス","商用","business"))
    court=any(w in text for w in ("貴族","宮廷","royal","aristocrat"))
    if business and court:raise ValueError("歩く場面は商談か宮廷を選んでください")
    if business or court:out["scene"]="商談" if business else "宮廷"
    if any(w in text for w in ("慎重","用心深","おそるおそる","cautious","careful")):out["personality"]="慎重"
    if any(word in text for word in ("きびきび","キビキビ","brisk")):
        if "personality" in out:
            raise ValueError("歩き方は「慎重」か「きびきび」のどちらかを指定してください")
        out["personality"]="きびきび"
    return out


def directions(item):
    changes={k:item[k] for k in ("personality","scene","emotion") if k in item and item[k]!="neutral"}
    if not changes:return None
    d=BOOK["base"].copy()
    if changes.get("personality")=="きびきび":d["brisk"]=1.
    for key,value in changes.items():
        code="緊張" if value=="tense" else value
        for channel,add in BOOK[key][code].items():d[channel]+=add
    return d


def direct_torso(p,d,t):
    from performance import turn
    r=p.rig
    turn(p,"chest",r.left,d["pitch"]+d.get("brisk",0)*.82*math.cos(2*math.tau*(t-.1)))
    turn(p,"head",r.left,d["gaze"]-d["pitch"]*.55)
    turn(p,"head",r.up,d["lead"]*math.sin(t*math.tau+.2))
    for s,sign in (("R",-1),("L",1)):
        turn(p,"clavicle."+s,r.front,sign*(d["posture"]-1))


def direct_arms(p,d,t):
    from performance import turn
    r=p.rig
    for s,sign in (("R",-1),("L",1)):
        drive=-sign*math.cos(t*math.tau+.15)
        lag=-sign*math.cos(t*math.tau-.253)
        lead=d["offer"] if s=="R" else 0.
        tension=d["tension"]
        # Keep one forearm offered, but let the opposite arm pass the hip.
        turn(p,"upper_arm."+s,r.left,-d["swing"]*drive+lead*(5*drive-4)+tension*(2+3*drive))
        turn(p,"upper_arm."+s,r.front,sign*(lead*6+tension*1))
        turn(p,"forearm."+s,r.left,-d["fold"]-d["lead"]*lag-lead*(40-5.5*lag)-tension*(12+4*sign))
        if d.get("brisk",0):
            # Bring the two hands through at different heights. The wrist follows
            # the elbow, then the fingers close towards the palm in sequence.
            from controls import fingers
            q=d["brisk"]
            wave=t*math.tau
            follow=-sign*math.cos(wave-.61)
            turn(p,"upper_arm."+s,r.left,q*(1.8-.68*sign+1.4*drive))
            turn(p,"upper_arm."+s,r.front,sign*q*(.85-.7*drive*drive))
            turn(p,"forearm."+s,r.left,-q*(1.1-.7*sign+1.5*lag))
            turn(p,"hand."+s,r.left,q*(1.5-3.4*follow))
            turn(p,"hand."+s,r.front,sign*q*(1.6+1.7*follow))
            curls={digit:rest+q*.026*(-sign)*math.cos(wave-.86-.16*j)
                   for j,(digit,rest) in enumerate((("thumb",.18),("index",.235),
                              ("middle",.266),("ring",.293),("pinky",.326)))}
            fingers(p,s,"open",1,t,curls=curls)
            if (r.obj.get("hm_actor")=="female" and r.obj.get("hm_bundled_actor")
                    and all(f"{k}{n}.{s}" in r.names for k in ("middle","ring") for n in (1,2,3))):
                # Ease the shared base of middle and ring fingers. Keep the
                # delayed closing gesture on the two joints beyond the web.
                from controls import finger_axis
                for digit,base in (("ring",.199),("middle",.204)):
                    p.joint(digit+"1."+s,finger_axis(r,digit,1,s),69*(base+.012*follow))
        if lead:
            # A soft wrist follows the elbow. Release the fingers in sequence.
            from controls import fingers
            pulse = math.sin(t*math.tau-.67)
            turn(p,"hand."+s,r.left,lead*(2.6+3.5*pulse))
            turn(p,"hand."+s,r.front,lead*sign*(2.5+2*lag))
            curls={k:c+.039*math.sin(t*math.tau-.88-.21*j) for j,(k,c) in enumerate(
                (("thumb",.067),("index",.10),("middle",.137),("ring",.166),("pinky",.19)))}
            fingers(p,s,"open",lead,t,curls=curls)
        if tension:
            from controls import fingers
            fingers(p,s,"grip",.09*tension+.012*lag,t,curls={"thumb":.185,"index":.211})


def proportion(r,ratio):
    """Reshape only a newly loaded blank mannequin, in armature rest space."""
    import bpy
    import numpy as np
    from contact import coords,transform
    from mathutils import Vector
    from rig import Rig
    ob=r.obj
    if not ob.get("white_figure") or not ob.get("hm_bundled_actor") or ob.get("hm_proportion"):
        raise ValueError("頭身変更は新規の白い人形だけで利用できます")
    r.require(["thigh.L","foot.L","head","upper_arm.L","upper_arm.R"])
    objects=[o for o in bpy.context.scene.objects if o.type=="MESH" and o.find_armature()==ob and not o.hide_render]
    head,=[o for o in objects if o.get("hm_plain_head")]
    arm={s:r.point("upper_arm."+s).copy() for s in ("R","L")}
    frame={o:ob.matrix_world.inverted()@o.matrix_world for o in objects}
    original={o:transform(frame[o],coords(o.data)) for o in objects}
    heel=min(p[:,2].min() for o,p in original.items() if o.name.startswith("12 · "))
    chin=float(original[head][:,2].min())
    crown=float(original[head][:,2].max())
    start=float((crown-heel)/(crown-chin))
    amount=max(-.3,min(1.25,(start-ratio)/3.3))
    legs=1-.105*amount
    arms=1-.065*amount
    ankle=r.point("foot.L").z
    hip=r.point("thigh.L").z
    shift=(hip-ankle)*(legs-1)
    factor=((chin+shift-heel)/(ratio-1))/(crown-chin)
    origin=np.asarray(r.point("head")).copy()
    origin[2]=chin
    # Preserve each rigid shoe. Translate the torso and scale the limbs
    # about their sockets, updating both rest bones and the matching shells.
    groups={}
    for bone in ob.data.bones:
        chain={bone.name,*[x.name for x in bone.parent_recursive]}
        for s in ("R","L"):
            if r.names["upper_arm."+s] in chain:groups[bone.name]=s
            elif r.names["foot."+s] in chain:groups[bone.name]="shoe"
            elif r.names["thigh."+s] in chain:groups[bone.name]="leg"
    def change(v,tag):
        if tag=="shoe":return v
        if tag=="leg":return (v.x,v.y,ankle+(v.z-ankle)*legs)
        if tag in arm:v=arm[tag]+(v-arm[tag])*arms
        return (v.x,v.y,v.z+shift)
    bpy.context.view_layer.objects.active=ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bones=ob.data.edit_bones
        points={b.name:(b.head.copy(),b.tail.copy()) for b in bones}
        for b in bones:
            tag=groups.get(b.name)
            h,t=points[b.name]
            b.head=change(h,tag)
            b.tail=change(t,tag)
    finally:bpy.ops.object.mode_set(mode="OBJECT")
    for o,p in original.items():
        n=int(o.name[:2])
        if n==12:continue
        if o==head:p=origin+(p-origin)*factor
        if 3<=n<=7:
            q=np.array(arm[o.name[-1]])
            p=q+(p-q)*arms
        if 8<=n<=11:p[:,2]=ankle+(p[:,2]-ankle)*legs
        else:p[:,2]+=shift
        raw=np.asarray(transform(frame[o].inverted(),p),np.float32)
        o.data.vertices.foreach_set("co",raw.ravel())
        o.data.update()
    bpy.context.view_layer.update()
    heights=transform(frame[head],coords(head.data))[:,2]
    result=float((heights.max()-heel)/np.ptp(heights))
    if abs(result-ratio)>.002:raise ValueError("頭身の再計測に失敗しました")
    ob["hm_proportion"]=result
    ob["hm_leg_factor"]=legs
    ob["hm_arm_factor"]=arms
    return Rig(ob)
