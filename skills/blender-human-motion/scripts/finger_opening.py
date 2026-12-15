"""Artist-specified changes in the distance between two deformed fingertip patches."""
import numpy as np

RULES={"finger_opening":("指定した開きに対して親指と指先の間隔が不足",
          "保持中の接触を保ち、放す順番と指の伸ばし方を確認する。手首を動かすだけでは指は開かない"),
       "digit_gain":("親指の動きと分けて測ると指定した指の開きが不足",
          "手首を基準に指定した指の動きを確認し、物を放すときの曲げ伸ばしや指の向きを調整する")}


def validate(items):
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("hand_openings は128区間以内の配列です")
    for i,item in enumerate(items):
        if (not isinstance(item,dict) or set(item)-{"min_digit_gain_mm"}!={"side","digit","start","by","end","min_gain_mm"}
                or item["side"] not in ("L","R") or item["digit"] not in ("index","middle","ring","pinky")
                or any(type(item[k]) is not int for k in ("start","by","end"))
                or not item["start"]<item["by"]<=item["end"]
                or type(item["min_gain_mm"]) not in (int,float) or not 0<item["min_gain_mm"]<=1e6):
            raise ValueError("hand_openings で左右、指、基準・到達・維持終了の整数コマ、開く距離の増分を指定してください")
        if "min_digit_gain_mm" in item:
            threshold=item["min_digit_gain_mm"]
            if type(threshold) not in (int,float) or not 0<threshold<=1e6:
                raise ValueError("min_digit_gain_mm は指定した指で開く量を正の mm で指定してください")
        for q in items[:i]:
            if (item["side"]==q["side"] and item["digit"]==q["digit"] and
                    max(item["start"],q["start"])<=min(item["end"],q["end"])):
                raise ValueError("同じ手の同じ指で開きの指定が重複しています")
    return items


def split_gain(reference,current):
    """Distribute the change in distance using both endpoint directions.
    With s = finger - thumb, (s1 - s0) dot (s1 + s0) = |s1|^2 - |s0|^2.
    Vectors are expressed in mm in a common rigid wrist frame.
    """
    a0,b0=reference
    a1,b1=current
    s0,s1=a0-b0,a1-b1
    length=np.linalg.norm(s0)+np.linalg.norm(s1)
    if length<1e-8:return None
    direction=(s0+s1)/length
    return float((a1-a0)@direction),float((b0-b1)@direction)


def hand_points(ref,now,points,mm):
    """Remove wrist travel and rotation. Skip changing stretch, shear or reflection."""
    try:relative=ref[:3,:3]@np.linalg.inv(now[:3,:3])
    except np.linalg.LinAlgError:return None
    if (not np.isfinite(relative).all() or np.linalg.det(relative)<=0 or
            not np.allclose(relative.T@relative,np.eye(3),rtol=0,atol=1e-4)):
        return None
    # Project float32 matrix noise onto the nearest rigid rotation.
    u,_,vt=np.linalg.svd(relative)
    return (np.asarray(points)-now[:3,3])@(u@vt).T*mm


class Opening:
    """Track fixed surface vertices from an authored reference frame, without action metadata."""
    def __init__(self,item,rig,probes,first,last,missing):
        self.data=dict(item,baseline_mm=None,minimum_gain_mm=None,minimum_frame=None,
                       samples=0,required=0,patches={})
        self.role="hand."+item["side"]
        self.split="min_digit_gain_mm" in item
        if self.split:
            self.reference=self.base_points=None
            self.data.update(minimum_digit_gain_mm=None,minimum_digit_frame=None,
                             thumb_gain_at_minimum_mm=None,total_gain_at_digit_minimum_mm=None,digit_samples=0)
        self.tips={}
        self.sources={}
        self.valid=first<=item["start"]<item["by"]<=item["end"]<=last
        if not self.valid:
            missing.add(self.role+" 指の開きの指定が検査範囲の外にあります")
            return
        self.wrist_name=wrist=rig.names.get(self.role)
        for name in ("thumb",item["digit"]):
            key=name+"3."+item["side"]
            owners=[obj for obj,pool in probes.items() if key in pool]
            if (key not in rig.names or not wrist or self.role in rig.ambiguous or key in rig.ambiguous or
                    rig.obj.data.bones[wrist] not in rig.obj.data.bones[rig.names[key]].parent_recursive or
                    len(owners)!=1 or
                    not probes[owners[0]].get(key+"_faces")):
                missing.add(key+" 指先の表面が不足または複数の候補があります")
                self.valid=False
                continue
            pool=probes[owners[0]]
            indices=pool[key][np.unique(pool[key+"_faces"])]
            if len(indices)<3:
                self.valid=False
                missing.add(key+" 指先の頂点が不足しています")
                continue
            self.sources.setdefault(owners[0],{})[key]=indices

    def collect(self,obj,xyz,matrix,p,world,f):
        if not self.valid or obj.name not in self.sources:return
        q=self.data
        if f!=q["start"] and not q["by"]<=f<=q["end"]:return
        if obj.hide_render:return
        from contact import transform
        for key,ids in self.sources[obj.name].items():
            if f==q["start"]:
                # Use actual distal faces, not the length or roll of the last bone.
                origin=np.asarray(world@p.point(key))
                points=transform(matrix,xyz[ids])
                distance=np.linalg.norm(points-origin,axis=1)
                if not np.isfinite(distance).all():continue
                ids=ids[np.argsort(distance,kind="stable")[-max(3,len(ids)//4):]]
                self.tips[key]=ids
                q["patches"][key]={"mesh":obj.name,"vertices":len(ids)}
            ids=self.tips.get(key)
            if ids is None:continue
            center=transform(matrix,xyz[ids]).mean(axis=0)
            if np.isfinite(center).all():self.current[key]=center

    def begin(self,ob):
        self.current={}
        if self.valid and self.split:
            self.wrist=np.asarray(ob.matrix_world@ob.pose.bones[self.wrist_name].matrix,dtype=float)

    def contribution(self,audit,f,metres,required,missing,gain):
        q=self.data
        start=f==q["start"]
        if not start:
            required["digit_gain"]+=1
        now=self.wrist
        if start:self.reference=now
        if self.reference is None:return
        tip,thumb=(self.current[k+"3."+q["side"]] for k in (q["digit"],"thumb"))
        points=hand_points(self.reference,now,(tip,thumb),metres*1000.)
        if points is None:
            missing.add(self.role+" 手首座標の変形で親指と指定指の動きを分離できません")
            return
        if start:
            self.base_points=points
            return
        if self.base_points is None:return
        split=split_gain(self.base_points,points)
        if split is None or abs(sum(split)-gain)>1e-3:
            missing.add(self.role+" 指ごとの開きの増分を算出できません")
            return
        digit_gain,thumb_gain=split
        if q["minimum_digit_gain_mm"] is None or digit_gain<q["minimum_digit_gain_mm"]:
            q.update(minimum_digit_gain_mm=digit_gain,minimum_digit_frame=f,
                     thumb_gain_at_minimum_mm=thumb_gain,total_gain_at_digit_minimum_mm=gain)
        q["digit_samples"]+=1
        audit.record("digit_gain",f,self.role,max(0.,q["min_digit_gain_mm"]-digit_gain),0.,"mm",
            component=q["digit"],start=q["start"],gain_mm=gain,digit_gain_mm=digit_gain,
            thumb_gain_mm=thumb_gain,min_digit_gain_mm=q["min_digit_gain_mm"])

    def measure(self,audit,f,metres,required,missing):
        q=self.data
        if not self.valid or (f!=q["start"] and not q["by"]<=f<=q["end"]):return
        if f!=q["start"]:
            required["finger_opening"]+=1
            q["required"]+=1
        if len(self.current)!=2:
            missing.add(self.role+" "+q["digit"]+" 指先の表面を追跡できません")
            return
        a,b=self.current.values()
        distance=float(np.linalg.norm(a-b)*metres*1000.)
        if not np.isfinite(distance):
            missing.add(self.role+" 指の開きが有限値になりません")
            return
        if f==q["start"]:
            q["baseline_mm"]=distance
            if self.split:self.contribution(audit,f,metres,required,missing,0.)
            return
        if q["baseline_mm"] is None:return
        gain=distance-q["baseline_mm"]
        if self.split:self.contribution(audit,f,metres,required,missing,gain)
        if q["minimum_gain_mm"] is None or gain<q["minimum_gain_mm"]:
            q.update(minimum_gain_mm=gain,minimum_frame=f)
        q["samples"]+=1
        audit.record("finger_opening",f,self.role,max(0.,q["min_gain_mm"]-gain),0.,"mm",
            component=q["digit"],start=q["start"],baseline_mm=q["baseline_mm"],
            measured_mm=distance,gain_mm=gain,min_gain_mm=q["min_gain_mm"])

    def finish(self,missing):
        q=self.data
        if self.split and (q["digit_samples"]!=q["required"] or not q["digit_samples"]):
            missing.add(self.role+" "+q["digit"]+" 指ごとの開きに未測定区間があります")
        if q["baseline_mm"] is None or q["samples"]!=q["required"] or not q["samples"]:
            missing.add(self.role+" "+q["digit"]+" 指の開きに未測定区間があります")
