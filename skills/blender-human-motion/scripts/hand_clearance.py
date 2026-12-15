"""Author-requested free space between a skinned hand and a convex prop.
All comparisons are in evaluated world space. No automatic change to the scene.
"""
import math
import numpy as np
from solid_contact import solid

RULES={"hand_clearance":("動作中の手と対象物の隙間が指定した距離を下回った",
                         "手が縁を通過する前の手首と上体の引き方、指を下ろす時刻を確認する")}
FIELDS={"side","object","start","end","min_mm"}


def validate(cues):
    if type(cues) is not list or len(cues)>128:
        raise ValueError("hand_clearances は128区間以内の配列です")
    for i,q in enumerate(cues):
        if (not isinstance(q,dict) or q.keys()!=FIELDS or q['side'] not in ('L','R')
                or type(q['object']) is not str or not q['object'].strip()
                or type(q['start']) is not int or type(q['end']) is not int or q['start']>q['end']
                or type(q['min_mm']) not in (int,float) or not 0<q['min_mm']<=1e6):
            raise ValueError("hand_clearances の左右、対象物、開始・終了コマと必要な隙間 min_mm を確認してください")
        if any(p['side']==q['side'] and p['object']==q['object'] and
               max(p['start'],q['start'])<=min(p['end'],q['end']) for p in cues[:i]):
            raise ValueError("同じ手と物の hand_clearances の区間が重なっています")
    return cues


def _edges(xyz,faces):
    pairs=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    # Shared and boundary edges are both needed on an open hand patch.
    return xyz[np.unique(np.sort(pairs,axis=1),axis=0)]


def edge_distance(a,b,best):
    """Interior closest points on two nonparallel segments.

    Endpoint and parallel cases are covered by the two vertex-to-face passes.
    A lower bound based on the boxes only prunes pairs that cannot improve best.
    """
    alo,ahi=a.min(axis=1),a.max(axis=1)
    blo,bhi=b.min(axis=1),b.max(axis=1)
    for i in range(0,len(a),256):
        lo=alo[i:i+256,None,:]
        hi=ahi[i:i+256,None,:]
        mask=np.all((lo<=bhi+best)&(hi>=blo-best),axis=2)
        j,k=np.nonzero(mask)
        if not len(j):continue
        p,q=a[i+j,0],b[k,0]
        u,v=a[i+j,1]-p,b[k,1]-q
        cross=np.cross(u,v)
        den=np.einsum('ij,ij->i',cross,cross)
        # Use the cross product directly to avoid subtracting almost equal dot products.
        s=np.einsum('ij,ij->i',np.cross(q-p,v),cross)
        t=np.einsum('ij,ij->i',np.cross(q-p,u),cross)
        take=(s>0)&(s<den)&(t>0)&(t<den)
        if take.any():
            d=np.einsum('ij,ij->i',(q-p)[take],cross[take])
            best=min(best,float(np.sqrt((d*d/den[take]).min())))
    return best


def distance(hand,prop,mm):
    """Minimum skin-to-solid distance in mm, including a skin inside the prop."""
    faces=np.asarray(prop.faces,dtype=np.int32)
    geom=solid(prop.xyz*mm,faces)
    if geom is None:return None
    pts,normals,_=geom
    ids=np.asarray(hand.faces,dtype=np.int32)
    xyz=hand.xyz*mm
    if not len(ids) or not np.isfinite(xyz).all():return None
    if hand.intersections(prop):return 0.
    # Faces can be wound in either direction. Compare against the interior.
    origin=pts[faces[:,0]]
    sign=np.sign(np.einsum('ij,ij->i',origin-pts.mean(axis=0),normals))
    n=normals*sign[:,None]
    offset=np.einsum('ij,ij->i',n,origin)
    skin=xyz[np.unique(ids)]
    low,high=pts.min(axis=0),pts.max(axis=0)
    inside=skin[np.all((skin>=low)&(skin<=high),axis=1)]
    if len(inside) and np.any(np.all(inside@n.T<=offset+1e-7,axis=1)):return 0.
    # A nearest-vertex-only test overestimates the distance at a table rim.
    best=float('inf')
    for point in prop.xyz:
        value=hand.bvh().find_nearest(point)[3]
        if value is None:return None
        best=min(best,value*mm)
    delta=np.maximum(np.maximum(low-skin,skin-high),0.)
    order=np.argsort(np.einsum('ij,ij->i',delta,delta))
    for j in order:
        if delta[j]@delta[j]>(best+.0001)**2:break
        value=prop.bvh().find_nearest(skin[j]/mm)[3]
        if value is None:return None
        best=min(best,value*mm)
    # Cull before building edge pairs, especially on dense skinned hands.
    tri=xyz[ids]
    near=np.all((tri.min(1)<=high+best)&(tri.max(1)>=low-best),axis=1)
    if near.any():best=edge_distance(_edges(xyz,ids[near]),_edges(pts,faces),best)
    return best if math.isfinite(best) else None


def _indices(mesh):
    ids=np.empty(len(mesh.loops),np.int32)
    mesh.loops.foreach_get("vertex_index",ids)
    return ids


def _region(mesh,ids):
    mesh.calc_loop_triangles()
    tris=np.empty((len(mesh.loop_triangles),3),np.int32)
    mesh.loop_triangles.foreach_get('vertices',tris.ravel())
    local=np.full(len(mesh.vertices),-1,np.int32)
    local[ids]=np.arange(len(ids))
    faces=local[tris]
    return faces[np.all(faces>=0,axis=1)]


class Clearance:
    def __init__(self,q,rig,first,last,scene,probes,missing):
        self.data=dict(q,samples=0,required=0,closest_frame=None,closest_mm=None)
        self.hand='hand.'+q['side']
        self.obj=q['object']
        self.valid=True
        if not first<=q['start']<=q['end']<=last:
            missing.add("手の隙間を測る全区間が必要です "+self.hand)
            self.valid=False
        side='.'+q['side']
        self.surfaces=[]
        covered=set()
        for name,pool in probes.items():
            if self.hand not in pool:continue
            ids=pool[self.hand]
            obj=scene.objects.get(name)
            if obj is None or not pool.get(self.hand+'_faces'):
                self.valid=False
                missing.add("手の隙間を測る三角形が不足 "+name)
                continue
            indexed=ids[np.unique(pool[self.hand+'_faces'])]
            for part in ('palm','thumb','index','middle','ring','pinky'):
                if np.intersect1d(indexed,pool.get(part+side,())).size:covered.add(part)
            self.surfaces.append((name,ids,len(obj.data.vertices),_indices(obj.data)))
        for part in ('palm','thumb','index','middle','ring','pinky'):
            roles=['hand'+side] if part=='palm' else [part+str(i)+side for i in range(1,4)]
            if part not in covered or any(k not in rig.names or k in rig.ambiguous for k in roles):
                self.valid=False
                missing.add("手の隙間を測る部位が不足 "+part+side)

    def sample(self,f,scene,graph,mm,audit,required,missing):
        q=self.data
        if not q['start']<=f<=q['end']:return
        q['required']+=1
        required['hand_clearance']+=1
        if not self.valid:return
        from contact import object_surface,coords,transform,Patch
        obj=scene.objects.get(self.obj)
        ev=obj.evaluated_get(graph) if obj and obj.type=='MESH' else None
        prop=object_surface(ev) if ev and 4<=len(ev.data.vertices)<=64 else None
        gaps=[]
        if prop:
            for name,ids,count,indices in self.surfaces:
                hand=scene.objects[name].evaluated_get(graph)
                mesh=hand.data
                if len(mesh.vertices)!=count or not np.array_equal(_indices(mesh),indices):
                    missing.add("手の評価後に頂点と面の対応が変化 "+name)
                    return
                faces=_region(mesh,ids)
                if not len(faces):
                    missing.add("評価後の手の面が不足 "+name)
                    return
                points=transform(hand.matrix_world,coords(mesh)[ids])
                gaps.append(distance(Patch(points,faces),prop,mm))
        if not gaps or None in gaps:
            missing.add("手の面と閉じた凸形状の隙間を測定できません "+self.hand+" / "+self.obj)
            return
        value=min(gaps)
        if q['closest_mm'] is None or value<q['closest_mm']:
            q.update(closest_mm=value,closest_frame=f)
        q['samples']+=1
        audit.record("hand_clearance",f,self.hand,max(0.,q['min_mm']-value),0.,"mm",
                     component=self.obj,object=self.obj,gap_mm=round(value,6),minimum_mm=q['min_mm'])
