"""Rest lengths in the object's physical metric, after intended shape keys, before skin."""
import numpy as np
from strain_history import History, Neighbours

def coords(data):
    out=np.empty(len(data)*3,dtype=np.float32)
    data.foreach_get("co",out)
    return out.reshape(-1,3)

def edge_ids(mesh):
    ids=np.empty(len(mesh.edges)*2,dtype=np.int32)
    mesh.edges.foreach_get("vertices",ids)
    return ids.reshape(-1,2)

def lengths(points,edges):
    return np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)

def absolute(keys):
    blocks=[b for b in keys.key_blocks if not b.mute]
    if not blocks:return
    if len(blocks)==1:return coords(blocks[0].data)
    t=min(max(keys.eval_time,blocks[0].frame),blocks[-1].frame)
    for i,(a,b) in enumerate(zip(blocks,blocks[1:])):
        if t>b.frame:continue
        if b.frame<=a.frame:return
        u=(t-a.frame)/(b.frame-a.frame)
        v=1-u
        def blend(mode):
            if mode=="KEY_LINEAR":return np.array([0.,v,u,0.])
            if mode=="KEY_BSPLINE":return np.array([v**3,4-6*u*u+3*u**3,4-6*v*v+3*v**3,u**3])/6
            # Cubic Hermite interpolation with symmetric tangent differences.
            s={"KEY_CARDINAL":.71,"KEY_CATMULL_ROM":.5}[mode]
            left,right=s*u*v*v,s*u*u*v
            return np.array([-left,v*v*(1+2*u)+right,u*u*(1+2*v)+left,-right])
        factors=v*blend(a.interpolation)+u*blend(b.interpolation)
        out=np.zeros((len(a.data),3),dtype=np.float32)
        for j,w in zip((max(0,i-1),i,i+1,min(len(blocks)-1,i+2)),factors):
            if w:out+=w*coords(blocks[j].data)
        return out

class Reference:
    def __init__(self,obj):
        self.obj=obj
        self.ids=edge_ids(obj.data)
        self.points=coords(obj.data.vertices)
        self.groups={}
        self.history=History()
        self.neighbours=None

    def matches(self,mesh):
        # Equal vertex counts alone cannot guarantee an edge correspondence.
        return len(mesh.edges)==len(self.ids) and np.array_equal(edge_ids(mesh),self.ids)

    def weights(self,name):
        group=self.obj.vertex_groups.get(name)
        if group is None:return 1.
        if name not in self.groups:
            idx=group.index
            w=[next((g.weight for g in v.groups if g.group==idx),0.) for v in self.obj.data.vertices]
            self.groups[name]=np.asarray(w,dtype=np.float32)[:,None]
        return self.groups[name]

    def neutral(self,graph):
        obj=self.obj
        if obj.show_only_shape_key:return None
        keys=obj.data.shape_keys.evaluated_get(graph)
        if not keys.use_relative:return absolute(keys)
        neutral=coords(keys.reference_key.data)
        for k in list(keys.key_blocks)[1:]:
            if not k.value or k.mute:continue
            if not k.relative_key:return None
            delta=coords(k.data)-coords(k.relative_key.data)
            neutral+=delta*k.value*(self.weights(k.vertex_group) if k.vertex_group else 1.)
        return neutral

    def measure(self,graph,matrix,points,edges,base):
        neutral=self.points
        if self.obj.data.shape_keys:
            neutral=self.neutral(graph)
            if neutral is None or len(neutral)!=len(points):return
            base=lengths(neutral,edges)
        # Inverse scale after a bone rotation may distort local lengths even
        # when the edge stays rigid in physical space. Omit the translation.
        transform=np.asarray(matrix.to_3x3(),dtype=np.float64)
        gram=transform.T@transform
        scale2=np.trace(gram)/3.
        if not np.isfinite(gram).all() or scale2<=0:return
        if np.max(np.abs(gram-np.eye(3)*scale2))<=1e-6*scale2:
            unit=scale2**.5
        else:
            if abs(np.linalg.det(transform))<1e-10*scale2**1.5:return
            neutral=neutral@transform.T
            base=lengths(neutral,edges)
            points=points@transform.T
            unit=1.
        current=lengths(points,edges)
        if not (np.isfinite(current).all() and np.isfinite(base).all()):return
        self.reference_points=neutral
        return base,current,points,unit

def record(audit,reference,graph,matrix,pts,edges,base,metres,style,f,name,missing,strain_check,index=None):
    result=reference.measure(graph,matrix,pts,edges,base)
    if result is None:
        missing.add("メッシュ："+name+" の形状基準または座標を照合できません")
        return
    rest,current,points,scale=result
    valid=rest>1e-10
    if not valid.all():
        missing.add("メッシュ："+name+" に基準長ゼロの辺があります")
    ratio=np.divide(current,rest,out=np.ones_like(current),where=valid)
    strain=np.maximum(ratio,1/np.maximum(.001,ratio))
    limit=3.*style
    if strain_check is not None:strain_check(f,name,strain,limit,current,points,edges)
    peak=int(np.argmax(strain))
    details={}
    mm=scale*metres*1000
    if index is not None:
        def area(j):
            if reference.neighbours is None:
                reference.neighbours=Neighbours(reference.obj.data)
            return reference.neighbours.shape(edges[j],reference.reference_points,points)
        changes=reference.history.observe(index,f,edges,ratio,strain,valid,limit,rest,current,mm,area)
    if strain[peak]>limit+1e-5:
        hit=strain>limit+1e-5
        delta=np.abs(current-rest)*mm
        largest=int(np.argmax(np.where(hit,delta,-1)))
        details=dict(vertices=edges[peak].tolist(),length_ratio=float(ratio[peak]),
                     affected_edges=int(hit.sum()),rest_mm=round(float(rest[peak])*mm,6),
                     current_mm=round(float(current[peak])*mm,6),largest_change_mm=round(float(delta[largest]),6),
                     largest_change_vertices=edges[largest].tolist(),compressed_edges=int(np.sum(hit & (ratio<1))),
                     under_3mm=int(np.sum(hit & (delta<3.))))
        if index is not None:details.update(changes)
    audit.record("mesh_strain",f,name,float(strain[peak]),limit,"ratio",**details)
