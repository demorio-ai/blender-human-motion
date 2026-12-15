"""Check explicit 'wait' vs 'freeze' cues on the evaluated world-space take.

Thresholds are animation tolerances. We do not infer the performer's intent from
a stationary pose. Imported takes can declare their own inclusive frame ranges.
"""
import json
import math

RULES={
    "wrist_stall":("止めずに通す指定区間で手首の移動が不足","前後の通過点と補間の速度を確認する。意図した停止や折り返しを区間から外す"),
    "offer_wrist":("差し出した手首が待機位置から動いた","肩と肘で位置を補い、手首の中心を固定する"),
    "offer_turn":("待機中に手の向きが変わった","掌と指先の軸を保ち、前腕で回旋を分ける"),
    "offer_frozen":("返事待ちの間に胴と両肘が静止している","手首を保ち、呼吸や肘の収まりを続ける。全身停止の演出は still を指定する"),
    "offer_still":("全身停止の指定中に関節が動いた","停止開始の姿勢と補間を保持する"),
    "offer_still_turn":("全身停止の指定中に関節が回転した","停止中のひねりや指先の補間を確認する"),
}


def validate(items):
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("offer_holds は128区間以内の配列です")
    for row in items:
        if (not isinstance(row,dict) or set(row)!={"start","end","side","mode"} or
                row["mode"] not in ("live","still") or row["side"] not in ("L","R") or
                any(type(row[k]) is not int for k in ("start","end")) or not row["start"]<row["end"]):
            raise ValueError("offer_holds に開始・終了の整数コマ、L/R、live/still を指定してください")
    for i,a in enumerate(items):
        for b in items[:i]:
            if max(a["start"],b["start"])<=min(a["end"],b["end"]) and (
                    a["side"]==b["side"] or a["mode"]!=b["mode"]):
                raise ValueError("offer_holds の指定が重複または矛盾しています")
    return items



def validate_transits(items):
    """An authored speed floor only for intentional, uninterrupted travel."""
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("hand_transits は128区間以内の配列です")
    for i,row in enumerate(items):
        if (not isinstance(row,dict) or set(row)!={"start","end","side","min_m_s"} or
                row["side"] not in ("L","R") or any(type(row[k]) is not int for k in ("start","end")) or
                not row["start"]<row["end"] or type(row["min_m_s"]) not in (int,float) or
                not 0<row["min_m_s"]<=1e6):
            raise ValueError("hand_transits に開始・終了の整数コマ、L/R、正の最低速度 min_m_s を指定してください")
        if any(row["side"]==b["side"] and max(row["start"],b["start"])<min(row["end"],b["end"])
               for b in items[:i]):
            raise ValueError("同じ手の移動指定に重なりがあります")
    return items


class Transit:
    """Distance between consecutive rendered frame positions, at scene fps."""
    def __init__(self,row,first,last,missing):
        self.data=dict(row,samples=0,slowest_m_s=None,at_frame=None)
        self.hand="hand."+row["side"]
        self.previous=None
        self.valid=first<=row["start"]<row["end"]<=last
        if not self.valid:
            missing.add(self.hand+" の移動指定が検査範囲の外にあります")

    def sample(self,audit,f,p,world,metres,fps,required,missing):
        q=self.data
        if not self.valid or not q["start"]<=f<=q["end"] or f!=int(f):return
        if self.hand not in audit.r.names:
            missing.add(self.hand+" の移動に必要な骨がありません")
            return
        pos=world@p.point(self.hand)
        if self.previous is not None:
            prev,point=self.previous
            speed=(pos-point).length*metres*fps
            if f!=prev+1 or not math.isfinite(speed):
                missing.add(self.hand+" の移動の測定が不連続です")
            else:
                if q["slowest_m_s"] is None or speed<q["slowest_m_s"]:
                    q.update(slowest_m_s=speed,at_frame=int(f))
                q["samples"]+=1
                required["wrist_stall"]+=1
                audit.record("wrist_stall",int(f),self.hand,max(0.,q["min_m_s"]-speed),0.,"m/s",
                             speed_m_s=round(speed,7),minimum_m_s=q["min_m_s"],previous_frame=int(prev))
        self.previous=(f,pos.copy())

    def finish(self,missing):
        q=self.data
        if self.valid and q["samples"]!=q["end"]-q["start"]:
            missing.add(self.hand+" の移動を全コマで検査できませんでした")


def declared(meta,missing):
    result=[]
    frames=meta.get("frames",{})
    for event,item in enumerate(meta.get("sequence",[])):
        if item.get("motion")!="palm_up" or item.get("pause_at")!="hold":continue
        keys=sorted(int(f) for f,v in frames.items() if v.get("event")==event and v.get("pause")=="hold")
        mode=item.get("pause_mode","live")
        if not keys or keys[-1]-keys[0]+1!=len(keys) or any(
                frames[str(k)].get("pause_mode")!=mode for k in keys):
            missing.add("待機区間の記録が欠落または不連続")
            continue
        end=keys[-1]
        # Regular phrases include an extra endpoint. Counted passages can start
        # the next event immediately, so never use a recovery pose as a target.
        following=frames.get(str(end+1),{})
        if following.get("event")==event and following.get("phase")==1:end+=1
        if end<=keys[0]:
            missing.add("待機の測定に必要な時間が不足")
            continue
        result.append(dict(start=keys[0],end=end,side=item["side"],mode=mode))
    return result


def plan(meta,action,extra,first,last,missing):
    rows=declared(meta,missing)
    if action and action.get("hm_offer_spec"):
        saved=json.loads(action["hm_offer_spec"])
        if saved!=rows:
            missing.add("保存した待機指示とActionの記録が不一致")
            rows=saved
    combined=validate(rows+[a for a in validate(extra) if a not in rows])
    for item in combined:
        if not first<=item["start"]<item["end"]<=last:
            missing.add(f'待機区間 {item["start"]}–{item["end"]} が検査範囲外または一部のみ')
    return [Hold(item) for item in combined if first<=item["start"]<item["end"]<=last]


def degrees(a,b):
    q=a.rotation_difference(b)
    return math.degrees(2*math.atan2(math.hypot(q.x,q.y,q.z),abs(q.w)))


class Hold:
    def __init__(self,item):
        self.data=dict(item,samples=0,body_max_mm=None,wrist_max_mm=None,turn_max_deg=None)
        self.first=item["start"]
        self.last=item["end"]
        self.hand="hand."+item["side"]
        self.still=item["mode"]=="still"
        self.anchor=None

    def sample(self,audit,t,p,world,metres,required,missing):
        if not self.first<=t<=self.last:return
        roles=("hips","head","forearm.L","forearm.R",self.hand)
        if not set(roles)<=p.rig.names.keys():
            missing.add("待機姿勢に必要なボーンが不足")
            return
        if self.still:roles=tuple(p.rig.names)
        rotation=world.to_quaternion()
        now={k:(world@p.point(k),rotation@p.delta(k)) for k in roles}
        if t==self.first:self.anchor=now
        if self.anchor is None:
            missing.add("待機開始の姿勢が未測定")
            return
        d=self.data
        d["samples"]+=1
        moves={k:(v[0]-self.anchor[k][0]).length*metres*1000 for k,v in now.items()}
        wrist=moves[self.hand]
        turn=degrees(self.anchor[self.hand][1],now[self.hand][1])
        d["body_max_mm"]=max(d["body_max_mm"] or 0.,max(v for k,v in moves.items() if k!=self.hand))
        d["wrist_max_mm"]=max(d["wrist_max_mm"] or 0.,wrist)
        d["turn_max_deg"]=max(d["turn_max_deg"] or 0.,turn)
        def record(code,role,value,limit,unit):
            required[code]+=1
            audit.record(code,t,role,value,limit,unit,hold_start=self.first,hold_end=self.last)
        record("offer_wrist",self.hand,wrist,1.,"mm")
        record("offer_turn",self.hand,turn,.35,"deg")
        if self.still:
            turns={k:degrees(self.anchor[k][1],v[1]) for k,v in now.items()}
            record("offer_still",max(moves,key=moves.get),max(moves.values()),.1,"mm")
            record("offer_still_turn",max(turns,key=turns.get),max(turns.values()),.05,"deg")

    def finish(self,audit,fps,required,missing):
        d=self.data
        if d["samples"]<self.last-self.first+1:
            missing.add("待機姿勢の測定が不足")
        elif not self.still:
            if (self.last-self.first)/fps<.20:
                missing.add("返事待ちの静止判定には0.2秒以上必要")
                return
            required["offer_frozen"]+=1
            audit.record("offer_frozen",self.last,"hips",max(0.,.1-d["body_max_mm"]),0.,"mm",
                         component="excursion_deficit",hold_start=self.first,hold_end=self.last,
                         excursion_mm=d["body_max_mm"],minimum_mm=.1)
