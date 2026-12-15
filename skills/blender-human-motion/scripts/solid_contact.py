"""Closed convex prop pairs, evaluated in world space including contact intervals.

No scene edits, masses, colliders, rigid body solver or sign from face winding.
An unsupported solid is an unmeasured pair, never a positive clearance.
"""
import numpy as np

RULES={"box_penetration":("運搬する物と台・障害物の体積が重なっている",
                         "つかむ前から置いた後まで、箱底と台の角の通り道を確認する")}
TOLERANCE_MM=.05


def validate(items):
    if not isinstance(items,list) or len(items)>128:
        raise ValueError("box_pairs は128組以内の配列です")
    seen=set()
    for pair in items:
        if (not isinstance(pair,list) or len(pair)!=2 or
                any(not isinstance(k,str) or not k.strip() for k in pair) or
                pair[0]==pair[1] or frozenset(pair) in seen):
            raise ValueError("box_pairs に異なる2つのメッシュ名を重複なく指定してください")
        seen.add(frozenset(pair))
    return [tuple(pair) for pair in items]


def pairs(explicit,holds,props):
    result=validate(explicit)
    seen={frozenset(x) for x in result}
    for box in sorted(holds):
        for other in sorted(props):
            key=frozenset((box,other))
            if box!=other and key not in seen:
                seen.add(key)
                result.append((box,other))
    return result


def unit(rows):
    lengths=np.linalg.norm(rows,axis=1)
    if np.any(lengths<1.e-10):return None
    return rows/lengths[:,None]


def solid(xyz,faces):
    """Verify a closed convex boundary, retain faces and edges for a separating axis test."""
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not 4<=len(xyz)<=64 or
            faces.shape!=(2*len(xyz)-4,3) or not np.isfinite(xyz).all() or
            faces.min()<0 or faces.max()>=len(xyz)):return None
    edges=np.concatenate([faces[:,[j,(j+1)%3]] for j in range(3)])
    links={(int(a),int(b)) for a,b in edges}
    if (len(links)!=len(edges) or len({a for a,b in links})!=len(xyz) or
            any((b,a) not in links for a,b in links)):return None
    a,b,c=xyz[faces].transpose(1,0,2)
    normals=unit(np.cross(b-a,c-a))
    if normals is None:return None
    signed=xyz@normals.T-np.einsum("ij,ij->i",a,normals)
    # Tolerate float32 mesh noise in mm, but reject flat, folded or concave faces.
    if (np.any((signed.max(0)>.001)&(signed.min(0)<-.001)) or
            np.any(np.abs(signed.mean(0))<.001)):return None
    edge=edges[edges[:,0]<edges[:,1]]
    directions=unit(xyz[edge[:,1]]-xyz[edge[:,0]])
    if directions is None:return None
    return xyz,normals,directions


def overlap(a,b):
    """Minimum translation to separate two solids in mm, including containment."""
    va,na,ea=a
    vb,nb,eb=b
    if np.any((va.max(0)<=vb.min(0))|(vb.max(0)<=va.min(0))):return 0.
    axes=np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3)
    lengths=np.linalg.norm(axes,axis=1)
    keep=lengths>1.e-9
    axes=np.concatenate((na,nb,axes[keep]/lengths[keep,None]))
    # Chunk projections for the upper vertex limit.
    depth=float("inf")
    for start in range(0,len(axes),1024):
        direction=axes[start:start+1024].T
        x,y=va@direction,vb@direction
        depth=min(depth,float((x.max(0)-y.min(0)).min()),float((y.max(0)-x.min(0)).min()))
        if depth<=0:return 0.
    return depth


def evaluated(obj,graph,mm):
    from contact import coords,transform
    if not obj or obj.type!='MESH':return None
    ev=obj.evaluated_get(graph)
    mesh=ev.data
    if not 4<=len(mesh.vertices)<=64:return None
    mesh.calc_loop_triangles()
    faces=np.empty((len(mesh.loop_triangles),3),dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices",faces.ravel())
    xyz=transform(ev.matrix_world,coords(mesh))*mm
    return solid(xyz,faces)


def measure(plan,audit,f,scene,graph,metres,required,missing):
    cache={}
    for name,other in plan:
        required['box_penetration']+=1
        for k in (name,other):
            if k not in cache:
                cache[k]=evaluated(scene.objects.get(k),graph,1000.*metres)
                if cache[k] is None:missing.add("閉じた凸形状を評価できません "+k)
        if cache[name] is None or cache[other] is None:continue
        value=overlap(cache[name],cache[other])
        audit.record('box_penetration',f,name,value,TOLERANCE_MM,'mm',component=other,object=other)
    return cache
