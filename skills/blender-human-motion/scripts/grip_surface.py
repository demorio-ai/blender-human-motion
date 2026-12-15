"""Measure per-zone projected skin area on finite box faces in evaluated millimetres.

This tests an intended pose and its clearance. It cannot infer applied force.
"""
from collections import defaultdict
import numpy as np
from box_grip import ZONES
from hand_clearance import _indices
from solid_contact import solid

RULES={
    "grip_patch":("箱の指定面に沿う掌・指の広がりが不足",
                  "該当する指と面を確認する。手首の位置と掌の向きを先に合わせてから指を調整する"),
    "grip_inside":("箱の奥まで手の表面が入り込んだ",
                   "手を箱の外へ戻し、面に沿う指と物体の位置を確認する")}
FACES=tuple(a+b for a in "+-" for b in "XYZ")
FIELDS={"object","start","end","right_face","band_mm","min_area_mm2"}

def validate(cues):
    if type(cues) is not list or len(cues)>128:
        raise ValueError("box_grasps は128区間以内の配列です")
    for i,q in enumerate(cues):
        if (not isinstance(q,dict) or not FIELDS<=q.keys()<=FIELDS|{'thumb_face'}
            or type(q['object']) is not str or not q['object'].strip()
            or type(q['start']) is not int or type(q['end']) is not int or q['start']>q['end']
            or q['right_face'] not in FACES or ('thumb_face' in q and
                (q['thumb_face'] not in FACES or q['right_face'][1]==q['thumb_face'][1]))
            or any(type(q[k]) not in (int,float) or not 1e-4<=q[k]<=1e6 for k in ('band_mm','min_area_mm2'))):
            raise ValueError("box_grasps の区間・対象・右手の面・親指の面・許容幅・面積を確認してください")
        if any(max(p['start'],q['start'])<=min(p['end'],q['end']) for p in cues[:i]):
            raise ValueError("箱を両手で持つ区間は重ねられません")
    return cues

def plan(cues,meta,first,last,missing):
    items=[dict(q,source='specified') for q in validate(cues)]
    if not meta.get('box_grips'):return items
    # Pair each authored interval separately. The hands may let go and regrip.
    pairs=defaultdict(set)
    for c in meta.get('contact_plan',[]):
        if c.get('grasp')=='box-side':
            pairs[(c['object'],c['first'],c['last'])].add(c['role'])
    if not pairs:missing.add("箱を握る両手の区間が不足")
    for (name,begin,end),roles in pairs.items():
        if roles!={'hand.L','hand.R'}:
            missing.add("箱を握る両手の区間が一致しません "+name)
            continue
        if begin>last or end<first:continue
        items.append(dict(object=name,start=max(begin,first),end=min(end,last),right_face='-X',
                          thumb_face='+Z',band_mm=3.,min_area_mm2=1.,source='box-side'))
    return items

def box(ev,mm):
    """Accept a rotated, mirrored or nonuniformly scaled local cuboid, never its AABB alone."""
    from contact import coords
    if not ev or len(ev.data.vertices)!=8:return None
    mesh=ev.data
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles)!=12:return None
    ids=np.empty((12,3),np.int32)
    mesh.loop_triangles.foreach_get('vertices',ids.ravel())
    xyz=coords(mesh).astype(float)
    low,high=xyz.min(0),xyz.max(0)
    if np.any(high<=low) or not np.all((xyz==low)|(xyz==high)):return None
    if len(np.unique(xyz,axis=0))!=8:return None
    axes=np.asarray(ev.matrix_world.to_3x3())
    scale=np.linalg.norm(axes,axis=0)
    if not np.all(np.isfinite(axes)) or np.any(scale<1e-8):return None
    basis=axes/scale
    if np.max(abs(basis.T@basis-np.eye(3)))>1e-5:return None
    center=.5*(low+high)
    factor=scale*mm
    if solid((xyz-center)*factor,ids) is None:return None
    return ev.matrix_world.inverted(),center,factor,.5*(high-low)*factor

def area_on_face(tri,half,face,band):
    from integrity import area
    axis='XYZ'.index(face[1])
    edge=half[axis]*(1 if face[0]=='+' else -1)
    lo,hi=-half,half.copy()
    lo[axis],hi[axis]=edge-band,edge+band
    return area(tri,lo,hi,project=axis)

def region_faces(mesh,pool,side):
    mesh.calc_loop_triangles()
    tris=np.empty((len(mesh.loop_triangles),3),np.int32)
    mesh.loop_triangles.foreach_get('vertices',tris.ravel())
    result={}
    for part in ZONES:
        key=part+'.'+side
        if key in pool:
            mask=np.zeros(len(mesh.vertices),bool)
            mask[pool[key]]=True
            faces=tris[mask[tris].all(axis=1)]
            if len(faces):result[part]=faces
    return result

class Hold:
    def __init__(self,q,rig,first,last,scene,probes,missing,side=None):
        self.sides=(side,) if side else ('R','L')
        self.data=dict(q,samples=0,required=0,zones={})
        self.valid=True
        if not first<=q['start']<=q['end']<=last:
            self.valid=False
            missing.add("箱の握りを測る全区間が必要です "+q['object'])
        self.meshes={}
        for name,pool in probes.items():
            mesh=scene.objects[name].data
            for s in self.sides:
                if 'hand.'+s not in pool:continue
                regions=region_faces(mesh,pool,s)
                if not regions:continue
                if name not in self.meshes:self.meshes[name]=(len(mesh.vertices),_indices(mesh),pool,{})
                self.meshes[name][3][s]=regions
        for s in self.sides:
            for part in ZONES:
                roles=['hand.'+s] if part=='palm' else [part+str(i)+'.'+s for i in range(1,4)]
                if (any(k not in rig.names or k in rig.ambiguous for k in roles) or
                    not any(part in groups.get(s,{}) for _,_,_,groups in self.meshes.values())):
                    self.valid=False
                    missing.add("箱の握りを測る骨または単独の面が不足 "+part+'.'+s)
                face=q['right_face']
                if s=='L':face=('-' if face[0]=='+' else '+')+face[1]
                if part=='thumb':face=q.get('thumb_face',face)
                self.data['zones'][part+'.'+s]=dict(face=face,minimum_mm2=None,at=None,below=0,max_inside_mm2=None)

    def sample(self,f,scene,graph,mm,audit,required,missing):
        q=self.data
        if not q['start']<=f<=q['end']:return
        q['required']+=1
        for k in RULES:required[k]+=len(q['zones'])
        if not self.valid:return
        from contact import coords,transform
        from integrity import area
        obj=scene.objects.get(q['object'])
        geom=box(obj.evaluated_get(graph),mm) if obj and obj.type=='MESH' else None
        band=q['band_mm']
        if geom is None or band>=float(min(geom[-1])):
            missing.add("閉じた直方体を確認できないか、許容幅が大きすぎます "+q['object'])
            return
        inv,center,scale,half=geom
        skin=defaultdict(list)
        for name,(n,indices,pool,groups) in self.meshes.items():
            ev=scene.objects[name].evaluated_get(graph)
            mesh=ev.data
            if len(mesh.vertices)!=n or not np.array_equal(_indices(mesh),indices):
                missing.add("箱を握る手の頂点または面の対応が変化 "+name)
                return
            points=(transform(inv@ev.matrix_world,coords(mesh))-center)*scale
            for s,regions in groups.items():
                # Use the actual triangulation of deforming quads and n-gons.
                active=region_faces(mesh,pool,s) if len(mesh.polygons)*3!=len(indices) else regions
                if active.keys()!=regions.keys():
                    missing.add('箱の握りを測る指の三角形が変化 '+name)
                    return
                for part,faces in active.items():
                    skin[part+'.'+s].append(points[faces])
        values={}
        for key,z in q['zones'].items():
            tris=np.concatenate(skin[key])
            if not np.isfinite(tris).all() or not np.any(np.linalg.norm(np.cross(
                    tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1)>1e-8):
                missing.add('箱の握りを測る手の面が無効 '+key)
                return
            values[key]=(area_on_face(tris,half,z['face'],band),area(tris,band-half,half-band))
        q['samples']+=1
        for key,(patch,inside) in values.items():
            z=q['zones'][key]
            if z['minimum_mm2'] is None or patch<z['minimum_mm2']:
                z.update(minimum_mm2=patch,at=f)
            z['max_inside_mm2']=max(inside,z['max_inside_mm2'] or 0.)
            short=max(0.,q['min_area_mm2']-patch)
            z['below']+=int(short>1e-5)
            part,s=key.split('.')
            role=('hand' if part=='palm' else part+'1')+'.'+s
            args=dict(component=q['object']+'/'+q['source']+'/'+key,object=q['object'],region=key,
                      face=z['face'],band_mm=band)
            audit.record('grip_patch',f,role,short,0.,'mm² deficit',area_mm2=round(patch,6),
                         minimum_mm2=q['min_area_mm2'],**args)
            audit.record('grip_inside',f,role,inside,0.,'mm²',**args)
