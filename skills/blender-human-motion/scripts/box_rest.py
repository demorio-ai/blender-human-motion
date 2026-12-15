"""Flat-bottom rest intervals in the moving support's frame, in mm.

An authored rest is stricter than not penetrating a table. Vertex identity
matters: a spinning box can have both a fixed centre and a zero gap.
"""
import json
import math

RULES={
 "rest_gap":("置いている間に底面と台が離れたか沈み込んだ","台の上面と箱底の高さを確認し、離す前後の位置キーを合わせる"),
 "rest_slide":("置いた物が台に対して滑ったか回った","台から見た底面の頂点を固定し、回転キーと補間も確認する"),
 "rest_edge":("底面が指定した台の上面からはみ出した","箱底の全体が載る位置と台の広さを確認する")}
KEYS={"object","support","gap_mm","slide_mm"}
EPS=.05


def validate(items,*,duration=None,names=None):
    recipe=duration is not None
    start,end=('from','to') if recipe else ('start','end')
    fields=KEYS|{start,end}
    def number(x):return type(x) in (int,float) and -1e7<=x<=1e7
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("台に置く区間は128件以内の配列で指定してください")
    for i,r in enumerate(items):
        if (not isinstance(r,dict) or set(r)!=fields or
            any(not isinstance(r[k],str) or not r[k].strip() or '\0' in r[k] or
                names is not None and r[k] not in names for k in ('object','support')) or
            r['object']==r['support'] or
            any(not number(r[k]) or r[k]<0 for k in ('gap_mm','slide_mm')) or
            not number(r[start]) or not number(r[end]) or r[start]>=r[end] or
            (not 0<=r[start]<r[end]<=duration if recipe else
             any(type(r[k]) is not int or abs(r[k])>1048574 for k in (start,end)))):
            raise ValueError("置く物と台、開始・終了、gap_mm と slide_mm を確認してください")
        if any(p['object']==r['object'] and max(p[start],r[start])<=min(p[end],r[end]) for p in items[:i]):
            raise ValueError("同じ物を置く時間帯が重複しています")
    return items


def save(spec,objects,meta,action,rate,n):
    rows=[]
    for item in spec:
        start=1+math.ceil(item["from"]*rate-1e-6)
        end=min(n,1+math.floor(item["to"]*rate+1e-6))
        if start>=end:
            meta["unknown"].append("台に置く区間の測定が2コマ未満 "+item["object"])
            continue
        rows.append(dict(object=objects[item['object']].name,support=objects[item['support']].name,
                         start=start,end=end,gap_mm=item['gap_mm'],slide_mm=item['slide_mm']))
    if rows:
        meta["box_rests"]=rows
        action["hm_rest_spec"]=json.dumps(rows,ensure_ascii=False,separators=(",",":"))


def plan(meta,action,explicit,first,last,missing):
    """Preserve authored obligations. Extra checks cannot relax or cancel them."""
    rows=[]
    if 'box_rests' in meta or action is not None and 'hm_rest_spec' in action:
        for source in ('meta','copy'):
            try:
                data=meta['box_rests'] if source=='meta' else json.loads(action['hm_rest_spec'])
                if not validate(data):raise ValueError
            except (KeyError,TypeError,ValueError,RecursionError):
                missing.add("台に置く区間の記録が欠落または不正です")
                continue
            if rows and data!=rows:missing.add("台に置く区間の保存記録が一致しません")
            rows=data
    result=[]
    for item in rows:
        a,b=item['start'],item['end']
        if str(a) not in meta['frames'] or str(b) not in meta['frames']:
            missing.add("置く区間の開始または終了の記録がありません "+item['object'])
            continue
        if a<=last and b>=first:result.append(Rest(item))
    for item in validate(explicit):
        if first>item["start"] or last<item["end"]:
            missing.add("指定した台への接触区間全体が必要です "+item['object'])
        if item not in rows:result.append(Rest(item))
    return result


def hull(points):
    # Monotone chain, CCW. The inputs are already verified as a convex solid.
    import numpy as np
    p=sorted(set(map(tuple,points)))
    def chain(it):
        out=[]
        for x,y in it:
            while len(out)>1:
                (a,b),(c,d)=out[-2:]
                if (c-a)*(y-b)-(d-b)*(x-a)>1e-8:break
                out.pop()
            out.append((x,y))
        return out[:-1]
    return np.asarray(chain(p)+chain(reversed(p)))


def geometry(v):
    import numpy as np
    return np.linalg.norm(v[:,None,:]-v[None,:,:],axis=2)


def axes(top):
    import numpy as np
    origin=top[0,:2]
    edge=top[1,:2]-origin
    length=np.linalg.norm(edge)
    if length<.001:return None
    u,v=edge/length
    return origin,np.array(((u,-v),(v,u)))


class Rest:
    def __init__(self,spec):
        self.data=dict(spec,samples=0,required=0)
        self.obj=spec["object"]
        self.support=spec["support"]
        self.origin=None
        self.valid=True

    def coordinates(self,body,table):
        """Return signed heights and planar coordinates relative to the top."""
        import numpy as np
        first=self.origin is None
        if first:
            self.bottom=np.flatnonzero(body[:,2]<=body[:,2].min()+.001)
            self.top=np.flatnonzero(table[:,2]>=table[:,2].max()-.001)
            if min(len(self.top),len(self.bottom))<3:return
            if len(hull(body[self.bottom,:2]))<3:return
            self.shape=geometry(body),geometry(table)
            # Pick a long axis once. Tied diagonals must not exchange IDs.
            far=np.linalg.norm(table[self.top,:2]-table[self.top[0],:2],axis=1).argmax()
            self.top[1],self.top[far]=self.top[far],self.top[1]
        else:
            for v,d in zip((body,table),self.shape):
                if len(v)!=len(d) or np.max(np.abs(geometry(v)-d))>EPS:return
        top=table[self.top]
        base=body[self.bottom]
        if (table[:,2].max()-top[:,2].min()>.001 or
            base[:,2].min()-body[:,2].min()>EPS):return
        pair=axes(top)
        if pair is None:return
        ref,frame=pair
        surface=(top[:,:2]-ref)@frame
        if first:
            self.surface=surface
            self.outline=hull(surface)
            if len(self.outline)<3:return
        elif np.max(np.abs(surface-self.surface))>EPS:return
        xy=(base[:,:2]-ref)@frame
        return xy,base[:,2]-top[:,2].mean()

    def read(self,body,table):
        import numpy as np
        result=self.coordinates(body,table)
        if result is None:return
        xy,z=result
        if self.origin is None:self.origin=xy
        edge=np.roll(self.outline,-1,axis=0)-self.outline
        inward=np.column_stack((-edge[:,1],edge[:,0]))/np.linalg.norm(edge,axis=1)[:,None]
        margin=(xy@inward.T-(self.outline*inward).sum(axis=1)).min()
        return dict(rest_gap=float(np.max(np.abs(z))),
                    rest_slide=float(np.max(np.linalg.norm(xy-self.origin,axis=1))),
                    rest_edge=max(0.,float(-margin)))

    def observe(self,cache,missing):
        shapes=cache.get(self.obj),cache.get(self.support)
        values=None
        if all(shape is not None for shape in shapes):
            values=self.read(shapes[0][0],shapes[1][0])
        if values is None:
            self.valid=False
            missing.add("静置の底面と水平な台を同定できないか、形状が変化 "+self.obj+" / "+self.support)
        return values

    def prime(self,first,scene,metres,missing):
        # For a crop inside a saved rest, keep its actual starting anchor.
        if not self.data['start']<first<=self.data['end']:return
        import bpy
        from solid_contact import evaluated
        scene.frame_set(self.data['start'])
        g=bpy.context.evaluated_depsgraph_get()
        self.observe({k:evaluated(scene.objects.get(k),g,metres*1000.)
                      for k in (self.obj,self.support)},missing)

    def sample(self,f,cache,audit,required,missing):
        q=self.data
        if not q['start']<=f<=q['end']:return
        q['required']+=1
        required.update(RULES.keys())
        if not self.valid:return
        values=self.observe(cache,missing)
        if values is None:return
        q['samples']+=1
        for code,limit in [('rest_gap',q['gap_mm']),('rest_slide',q['slide_mm']),('rest_edge',EPS)]:
            distance=values[code]
            if distance>q.get(code+'_mm',-1):
                q[code+'_mm']=distance
                q[code+'_frame']=f
            audit.record(code,f,self.obj,distance,limit,'mm',component=self.support,
                         support=self.support,start=q['start'],end=q['end'])
