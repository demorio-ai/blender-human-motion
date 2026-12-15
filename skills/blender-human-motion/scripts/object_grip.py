"""Check authored contacts in the moving prop's frame. No pose changes."""
import json
import numpy as np
from mathutils import Vector
from rig import DIGITS

RULES={
    'grip_gap':('保持する指が物の表面から離れた','指ごとの接点と握る順番を確認'),
    'grip_slip':('保持中に指と物の接点がずれた','物体の回転と指の追従を確認'),
    'grip_side':('スマホを支える面が入れ替わった','親指は画面側、他の指は背面か底面で確認'),
    'grip_space':('添え手が指定した範囲に入った','食材上の添え手の位置と道具の軌道を見直す'),
    'grip_cross':('道具と支持物の表面が交差','移動と持ち上げの順番、接地する高さを確認'),
}
PROFILES={'pen':DIGITS[:3],'phone':DIGITS,'handle':(*DIGITS,'palm'),'guide':DIGITS}

def validate(rows):
    if not isinstance(rows,list) or len(rows)>128:
        raise ValueError("object_grips は128区間以内の配列です")
    for q in rows:
        if (not isinstance(q,dict) or set(q)-{'object','side','digits','start','end','gap_mm','slip_mm'}
                or q.get('side') not in ('R','L') or type(q.get('object'))!=str or not q['object'].strip()
                or not isinstance(q.get('digits'),list) or not 1<=len(q['digits'])<=6
                or any(d not in (*DIGITS,'palm') for d in q['digits']) or len(set(q['digits']))!=len(q['digits'])
                or type(q.get('start'))!=int or type(q.get('end'))!=int or q['start']>q['end']
                or any(type(q.get(k,1)) not in (float,int) or not 0<q.get(k,1)<=1000 for k in ('gap_mm','slip_mm'))):
            raise ValueError("object_grips の物体名・左右・指・区間・許容値を確認してください")
    return rows

def plan(meta,act,options,missing):
    from intent import GRASPS
    spec=meta.get('tool_grips')
    saved=act.get('hm_tool_grips') if act else None
    entries=[dict(q,kind='custom') for q in validate(options.get('object_grips',[]))]
    if (spec is None and saved is None and not any(isinstance(x.get('motion'),str) and x['motion'] in GRASPS
                                                      for x in meta.get("sequence",[]))):
        return entries,[],[]
    try:
        if (not saved or not isinstance(spec,dict) or json.loads(saved)!=spec
                or not isinstance(spec['objects'],list) or not 1<=len(spec['objects'])<=20
                or not all(type(n)==str and n for n in spec['objects'])
                or not isinstance(spec['contacts'],list) or not 1<=len(spec['contacts'])<=2):
            raise ValueError
        rows=[]
        for q in spec['contacts']:
            if q['object'] not in spec['objects']:raise ValueError
            raw=dict(q)
            kind=raw.pop('kind')
            raw['digits']=list(PROFILES[kind])
            validate([raw])
            rows.append(dict(raw,kind=kind))
        action=meta['sequence'][0]
        expected={'phone_grip':['phone'],'pen_grip':['pen'],'kitchen_prep':['handle','guide']}[action['motion']]
        if ([q['kind'] for q in rows]!=expected or rows[0]['side']!=action['side']
                or (len(rows)==2 and (rows[1]['side']==rows[0]['side'] or spec.get('clearance') not in spec['objects']))):
            raise ValueError
        pairs=spec.get('pairs',[])
        if (not isinstance(pairs,list) or not 1<=len(pairs)<=16 or
                any(not isinstance(pair,list) or len(pair)!=2 or any(n not in spec['objects'] for n in pair) for pair in pairs)):
            raise ValueError
        return entries+rows,spec['objects'],pairs
    except (TypeError,KeyError,ValueError,IndexError,RecursionError):
        missing.add("保存した道具と指の保持条件がないか一致しない")
        return entries,[],[]

def nearest(points,patch):
    # World space. AABB distance is a lower bound, also for a rotated mesh.
    lo=np.maximum(np.maximum(patch.lo-points,points-patch.hi),0.)
    bound=np.einsum("ij,ij->i",lo,lo)
    tree=patch.bvh()
    best=(float('inf'),None,None)
    for index in np.argsort(bound):
        if bound[index]>best[0]**2:break
        hit,_,_,dist=tree.find_nearest(tuple(points[index]))
        if dist is not None and dist<best[0]:best=(dist,int(index),hit)
    return best

class Grip:
    def __init__(self,spec,first,last,missing):
        self.spec=spec
        self.side=spec['side']
        self.anchor={}
        self.reference=None
        self.data={**spec,'samples':0,'zones':{}}
        if spec['kind']=='custom' and not first<=spec['start']<=spec['end']<=last:
            missing.add('保持区間の一部または全部が検査範囲外 '+spec['object'])
    def rigid(self,prop,shape):
        # Translation/rotation may change. Local shape, connectivity, handedness
        # and the length metric must be stable to transport the original anchor.
        if not shape:return False
        linear=np.asarray(prop.matrix_world.to_3x3(),dtype=np.float64)
        gram=linear.T@linear
        det=np.linalg.det(linear)
        if not np.isfinite(det) or not det or np.linalg.cond(linear)>1e6:return False
        local=np.empty(len(prop.data.vertices)*3,np.float32)
        prop.data.vertices.foreach_get("co",local)
        if not np.isfinite(local).all():return False
        if self.reference is None:
            if self.data["samples"]!=1:return False
            self.reference=(local,shape.faces.copy(),gram,det)
            return True
        coords,faces,metric,sign=self.reference
        lengths=np.sqrt(np.diag(metric))
        return (det*sign>0 and np.array_equal(local,coords) and np.array_equal(shape.faces,faces)
                and np.all(np.abs(gram-metric)<=2e-5*np.outer(lengths,lengths)))

    def sample(self,f,prop,shape,cloud,tags,scale,audit,required,missing):
        q=self.spec
        if prop.name!=q['object'] or f<q['start'] or f>q['end']:return
        name=prop.name
        component='hand.'+self.side
        self.data['samples']+=1
        rigid=self.rigid(prop,shape)
        first=self.data["samples"]==1
        if not rigid and q["start"]!=q["end"]:
            missing.add("形状や縮尺が変わるか基準を取れない物体のずれは未測定 "+name)
        for digit in q['digits']:
            required['grip_gap']+=1
            if not first:required['grip_slip']+=1
            if q['kind']=='phone':required['grip_side']+=1
            key=(self.side,digit)
            best=float('inf')
            found=None
            if shape:
                for ob,group,indices in cloud.get(key,[]):
                    # Do not count a neighbouring finger's shared web vertices.
                    ids=np.unique(indices)
                    ids=ids[tags[ob][self.side][ids]==('palm',*DIGITS).index(digit)]
                    if not len(ids):continue
                    pts=cloud['_points'][ob.name_full][ids]*.001
                    gap,i,hit=nearest(pts,shape)
                    if gap<best:best,found=gap,(ob,int(ids[i]),hit)
            if found is None:
                missing.add("保持する皮膚または物体面が未測定 "+name+" / "+digit+"."+self.side)
                continue
            inv=prop.matrix_world.inverted_safe()
            if first and rigid:
                ob,idx,_=found
                self.anchor[digit]=(ob.name_full,idx,inv@Vector(cloud['_points'][ob.name_full][idx]*.001))
            shift=None
            if not first and rigid and digit in self.anchor:
                body,idx,rest=self.anchor[digit]
                if body not in cloud['_points'] or idx>=len(cloud['_points'][body]):
                    missing.add("接点の頂点が変化 "+body)
                else:
                    shift=(Vector(cloud['_points'][body][idx]*.001)-prop.matrix_world@rest).length*scale
            gap=best*scale
            zone=self.data['zones'].setdefault(digit,dict(max_gap_mm=0.,max_slip_mm=None,samples=0,slip_samples=0))
            zone['samples']+=1
            for code,value,lim,field in [('grip_gap',gap,q.get('gap_mm',2.),'gap'),('grip_slip',shift,q.get('slip_mm',2.),'slip')]:
                if value is None:continue
                if field=='slip':zone['slip_samples']+=1
                audit.record(code,f,component,value,lim,'mm',component=digit,object=name)
                if value>=(zone['max_'+field+'_mm'] or 0.):
                    zone['max_'+field+'_mm']=round(value,5)
                    zone[field+'_frame']=float(f)
            if q['kind']=='phone':
                pt=inv@found[2]
                back=pt.x*(1 if self.side=='R' else -1)
                good=pt.z<-.064 if digit=='pinky' else back<0 if digit=='thumb' else back>0
                audit.record('grip_side',f,component,int(not good),0,'side',component=digit,object=name)

def props(meta,tools,pairs,surfaces,parts,record,f,scale,audit,required,missing):
    for a,b in pairs:
        one,two=surfaces.get(a),surfaces.get(b)
        if one and two:
            required['grip_cross']+=1
            audit.record('grip_cross',f,a,one.intersections(two),0,'triangle_pairs',component=b,object=a)
        else:missing.add("支持物との交差を未測定 "+a+" / "+b)
    spec=meta.get('tool_grips')
    for grip in tools:
        if grip.spec['kind']!='guide':continue
        name=spec.get('clearance')
        role='hand.'+grip.side
        if not isinstance(name,str) or not surfaces.get(name) or not parts.get(role):
            missing.add("添え手の隙間を未測定")
            continue
        gap=min(nearest(p.xyz,surfaces[name])[0] for p in parts[role])*scale
        required['grip_space']+=1
        if gap<record.get('minimum_mm',float('inf')):
            record.update(minimum_mm=round(gap,4),at=f,side=grip.side,object=name)
        audit.record('grip_space',f,role,max(0.,10.-gap),0.,'mm',component=name,object=name,distance_mm=round(gap,4))
