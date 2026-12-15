"""Artist-specified lifting cues, measured on the saved world-space motion.

A mesh centre is not a physical centre of mass. No weight or joint force is
inferred. An explicit interval keeps deliberate arm-only lifts valid by default.
"""
import numpy as np

RULES={
 "lift_rise":("指定した区間で箱が十分上がっていない","実際の箱の高さと持ち上げる区間を確認する"),
 "lift_dip":("箱を上げる前に腰を沈める動きが不足","箱が台にあるうちに膝と腰を使う時刻を調整する"),
 "lift_lead":("箱が上がるまでの腰の戻りが不足","腰が上向きに動き始めてから両手で引き上げる"),
 "lift_draw":("最も高い位置で箱の引き寄せが不足","手首と膝の余裕を保ちながら箱の通り道を調整する")}
FIELDS={"object","start","end","min_rise_mm","min_dip_mm","min_lead_mm","min_draw_mm"}
TAKEOFF_MM=1.


def validate(items):
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("box_lifts は128区間以内の配列です")
    for n,row in enumerate(items):
        if (not isinstance(row,dict) or not {"object","start","end","min_rise_mm"}<=row.keys()<=FIELDS or
            not isinstance(row["object"],str) or not row["object"].strip() or
            type(row["start"]) is not int or type(row["end"]) is not int or row["start"]>=row["end"] or
            any(type(v) not in (float,int) or not 0<v<=1e6 for k,v in row.items() if k.startswith("min_")) or
            row["min_rise_mm"]<=TAKEOFF_MM):
            raise ValueError("box_lifts で対象、開始・終了コマ、上昇量（1 mm超）と必要な演出の距離を指定してください")
        for prev in items[:n]:
            if prev["object"]==row["object"] and max(prev["start"],row["start"])<=min(prev["end"],row["end"]):
                raise ValueError("同じ対象で box_lifts の区間が重複しています")
    return items


class Lift:
    def __init__(self,row,first,last,missing):
        self.spec=row
        self.obj=row["object"]
        self.data=dict(row,samples=0,required=0)
        self.forward=None
        self.valid=first<=row['start'] and row['end']<=last
        self.takeoff=None
        if not self.valid:missing.add("持ち上げの全区間が必要です "+self.obj)

    def sample(self,f,scene,graph,p,world,r,metres,missing):
        q=self.data
        if not q['start']<=f<=q['end']:return
        q['required']+=1
        if not self.valid:return
        if 'hips' not in r.names:
            missing.add('持ち上げの腰を同定できません '+self.obj)
            self.valid=False
            return
        from solid_contact import evaluated
        mm=metres*1000.
        shape=evaluated(scene.objects.get(self.obj),graph,mm)
        if shape is None:
            missing.add('持ち上げる凸形状を評価できません '+self.obj)
            self.valid=False
            return
        points=shape[0]
        distances=np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2)
        if self.forward is None:self.geometry=distances
        if distances.shape!=self.geometry.shape or np.max(np.abs(distances-self.geometry))>.05:
            missing.add("持ち上げる対象の形状または頂点の順が変化 "+self.obj)
            self.valid=False
            return
        center=points.mean(axis=0)
        hip=(world@p.point('hips')).z*mm
        if self.forward is None:
            axis=np.asarray(world.to_3x3()@r.front)[:2]
            length=np.linalg.norm(axis)
            if f!=q['start'] or not np.isfinite(length) or length<1.e-8:
                missing.add('持ち上げの基準コマまたは前方が不明 '+self.obj)
                self.valid=False
                return
            self.forward=axis/length
        self.add(f,float(center[2]),float(-center[:2]@self.forward),hip)

    def add(self,f,z,pull,hip):
        q=self.data
        if not q['samples']:
            self.base=(z,pull,hip)
            self.bottom=(hip,f)
            self.high=(z,f,pull)
        q['samples']+=1
        if z>self.high[0]:self.high=z,f,pull
        if self.takeoff is None:
            if z-self.base[0]>=TAKEOFF_MM:
                # Only the first crossing counts; bending later cannot repair a missed cue.
                t0,z0,h0=self.previous
                mix=(self.base[0]+TAKEOFF_MM-z0)/(z-z0)
                self.takeoff=(t0+mix*(f-t0),h0+mix*(hip-h0))
            elif hip<self.bottom[0]:
                self.bottom=hip,f
        self.previous=f,z,hip

    def finish(self,audit,required,missing):
        q=self.data
        if not self.valid:return
        if not q['samples'] or q['samples']!=q['required'] or self.previous[0]!=q['end']:
            missing.add("持ち上げの測定が不足 "+self.obj)
            return
        def check(kind,f,value):
            q[kind+"_mm"]=value
            key="min_"+kind+"_mm"
            if key in q:
                code='lift_'+kind
                required[code]+=1
                audit.record(code,f,self.obj,max(0.,q[key]-value),0.,'mm',component=kind,
                             minimum_mm=q[key],observed_mm=value,start=q["start"],end=q["end"])
        high,peak,pull=self.high
        q.update(peak_frame=peak,takeoff_mm=TAKEOFF_MM)
        check('rise',peak,high-self.base[0])
        if self.takeoff is None:
            missing.add("箱の上昇開始を観測できません "+self.obj)
            return
        when,h=self.takeoff
        low,dip=self.bottom
        q.update(takeoff_frame=when,dip_frame=dip)
        check('dip',dip,self.base[2]-low)
        check('lead',when,h-low)
        check('draw',peak,pull-self.base[1])
