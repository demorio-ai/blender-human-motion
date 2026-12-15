"""Optional acting cues for lowering a hand. Z is world up, distances use scene units.
An elbow may naturally rise as the torso recovers. Bound an up-then-down
excursion only when the author asks for it, using both sides of the peak.
"""
import math

RULES={
    "elbow_rebound":("腕を戻す間に肘が指定幅より高く上がって再び下がった",
                     "上体が起きる時刻と肘の向き、台を離れてからの手の高さを見直す"),
    "elbow_early_rise":("腕を戻し始めるときに肘が指定幅より上がった",
                        "指が離れる前後の上体の戻りと肘の通り道を確認する"),
    "elbow_speed":("腕を戻す間に肘の速度が指定を超えた",
                   "前後の肘と手首の軌道、接触が切れる時刻、補間の速度を確認する"),
    "wrist_lowering":("手首が指定した距離まで下りなかった",
                      "開始と終了の高さを確かめ、手と周囲が離れてから下ろす")
}
BASE={"side","start","end","max_rebound_mm","min_drop_mm"}
EARLY={"by","max_early_rise_mm"}
LIMITS={"max_speed_mm_s"}|EARLY|BASE

def validate(cues):
    if type(cues) is not list or len(cues)>128:
        raise ValueError("arm_returns は128区間以内の配列です")
    for i,q in enumerate(cues):
        if (not isinstance(q,dict) or not BASE<=q.keys()<=LIMITS
            or q["side"] not in ("L","R")
            or type(q["start"]) is not int or type(q["end"]) is not int or q["start"]>=q["end"]
            or any(type(v) not in (int,float) or not 0<=v<=1e6 for k,v in q.items() if k.endswith(("_mm","_mm_s")))
            or q["min_drop_mm"]<=0 or q.get("max_speed_mm_s",1)<=0):
            raise ValueError("arm_returns の左右とフレーム範囲、肘の許容幅と手首を下ろす距離を確認してください")
        if q.keys()&EARLY and (not EARLY<=q.keys() or type(q["by"]) is not int or not q["start"]<q["by"]<q["end"]):
            raise ValueError("by は区間内の整数コマ。max_early_rise_mm と一緒に指定してください")
        if any(p["side"]==q["side"] and max(q["start"],p["start"])<=min(q["end"],p["end"]) for p in cues[:i]):
            raise ValueError("同じ側の arm_returns の区間が重なっています")
    return cues

def rebound(rows):
    """Largest excursion above a preceding AND a following low (linear time)."""
    right=[len(rows)-1]*len(rows)
    for j in range(len(rows)-2,-1,-1):
        k=right[j+1]
        right[j]=j if rows[j][1]<=rows[k][1] else k
    low=0
    best=(0.,0,0,0)
    for i,(_,z) in enumerate(rows):
        if z<rows[low][1]:low=i
        value=z-max(rows[low][1],rows[right[i]][1])
        if value>best[0]:best=value,low,i,right[i]
    return best

class ArmReturn:
    def __init__(self,q,first,last,rig,missing):
        self.data=dict(q,samples=0,required=0)
        self.elbow="forearm."+q["side"]
        self.wrist="hand."+q["side"]
        self.rows=[]
        self.previous=None
        self.valid=first<=q["start"]<q["end"]<=last
        if not self.valid:missing.add("腕を戻す全区間が必要です "+self.elbow)
        if any(k not in rig.names or k in rig.ambiguous for k in (self.elbow,self.wrist)):
            self.valid=False
            missing.add("腕を戻す肘と手首を同定できません "+self.elbow)

    def sample(self,f,p,world,metres,fps,missing):
        d=self.data
        if not d["start"]<=f<=d["end"]:return
        d["required"]+=1
        if not self.valid:return
        # Keep world translation and the armature's object scale. Convert once.
        mm=metres*1000.
        xyz=tuple(x*mm for x in world@p.point(self.elbow))
        wrist_z=(world@p.point(self.wrist)).z*mm
        self.add(f,xyz,wrist_z,fps,missing)

    def add(self,f,xyz,wrist_z,fps,missing):
        q=self.data
        if (not all(math.isfinite(v) for v in (*xyz,wrist_z,fps,f)) or fps<=0
            or self.previous and f<=self.previous[0]):
            self.valid=False
            missing.add("腕を戻す座標か時刻が不正 "+self.elbow)
            return
        z=xyz[2]
        if self.previous is None:
            self.start=wrist_z
            self.low=z
            self.rise=(0.,f)
            self.speed=(0.,f,f)
        else:
            before,point=self.previous
            speed=math.dist(point,xyz)*fps/(f-before)
            if speed>self.speed[0]:self.speed=speed,before,f
            self.low=min(z,self.low)
            if "by" in q and f<=q["by"] and z-self.low>self.rise[0]:
                self.rise=z-self.low,f
        self.previous=f,xyz
        self.drop=self.start-wrist_z
        self.rows.append((f,z))
        q["samples"]+=1

    def finish(self,audit,required,missing):
        q=self.data
        if not self.valid:return
        if (q["samples"]!=q["required"] or q["samples"]<3
            or self.rows[0][0]!=q["start"] or self.rows[-1][0]!=q["end"]
            or "by" in q and not any(f==q["by"] for f,z in self.rows)):
            missing.add("腕を戻す測定が不足 "+self.elbow)
            return
        def record(code,frame,part,value,limit,unit="mm",**extra):
            required[code]+=1
            audit.record(code,frame,part,value,limit,unit,start=q["start"],end=q["end"],**extra)
        value,lo,peak,hi=rebound(self.rows)
        frame=self.rows[peak][0]
        a,b=self.rows[lo][0],self.rows[hi][0]
        rate,prev,last=self.speed
        q.update(rebound_mm=value,peak_frame=frame,before_frame=a,after_frame=b,
                 drop_mm=self.drop,peak_speed_mm_s=rate,speed_interval=[prev,last])
        record("elbow_rebound",frame,self.elbow,value,q["max_rebound_mm"],before_frame=a,after_frame=b)
        record("wrist_lowering",q["end"],self.wrist,max(0.,q["min_drop_mm"]-self.drop),0.,
               minimum_mm=q["min_drop_mm"],observed_mm=self.drop)
        if "by" in q:
            amt,when=self.rise
            q.update(early_rise_mm=amt,early_frame=when)
            record("elbow_early_rise",when,self.elbow,amt,q["max_early_rise_mm"],by=q["by"])
        if "max_speed_mm_s" in q:
            record("elbow_speed",last,self.elbow,rate,q["max_speed_mm_s"],"mm/s",from_frame=prev)
        self.rows.clear()
