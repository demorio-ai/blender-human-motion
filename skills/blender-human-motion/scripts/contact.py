"""Surface probes. Work in evaluated scene space and keep the finite support footprint."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def regions(r, obj):
    names = {n:role for role,n in r.names.items()}
    groups = {}
    for group in obj.vertex_groups:
        b = group.name
        if b not in r.parents:continue
        while b and b not in names:
            b = r.parents.get(b)
        groups[group.index]=names.get(b,"")
    pools={}
    for v in obj.data.vertices:
        weights=[(g.weight,groups[g.group]) for g in v.groups if g.weight>0 and g.group in groups]
        if not weights: continue
        role=max(weights)[1]
        limb,_,side=role.partition(".")
        if side in ("L","R"):
            if limb.startswith(("hand","thumb","index","middle","ring","pinky")):
                pools.setdefault("hand."+side,[]).append(v.index)
                if limb=="hand":
                    pools.setdefault("palm."+side,[]).append(v.index)
                else:
                    if not limb.startswith("thumb"):
                        pools.setdefault(limb.rstrip("123")+"."+side,[]).append(v.index)
                    part="thumb." if limb.startswith("thumb") else "digits."
                    pools.setdefault(part+side,[]).append(v.index)
            if limb in ("upper_arm","forearm"):
                pools.setdefault("arm."+side,[]).append(v.index)
            if limb=="forearm":
                pools.setdefault("forearm."+side,[]).append(v.index)
        if limb in ("thigh","shin") and side in ("L","R"):
            pools.setdefault(("lower." if limb=="shin" else "thigh.")+side,[]).append(v.index)
        if limb=="shin" and side in ("L","R"):
            pools.setdefault("knee."+side,[]).append(v.index)
        if role=="head":
            pools.setdefault("head",[]).append(v.index)
        if role in ("hips","spine","chest","neck"):
            pools.setdefault("torso",[]).append(v.index)
        if role in ("hips","thigh.L","thigh.R"):
            pools.setdefault("seat",[]).append(v.index)
        if role.startswith(("index3.","thumb3.","middle3.","ring3.","pinky3.")):
            pools.setdefault(role,[]).append(v.index)
        if role.startswith(("foot.","toe.","shin.")):
            s=role[-1]
            if sum(w for w,b in weights if b in ("foot."+s,"toe."+s))>.5:
                pools.setdefault("sole."+s,[]).append(v.index)
    return {k:np.asarray(v,dtype=np.int32) for k,v in pools.items()}


def coords(mesh):
    a=np.empty((len(mesh.vertices),3),np.float32)
    mesh.vertices.foreach_get("co",a.ravel())
    return a


def transform(matrix,points):
    mat=np.asarray(matrix)
    return points @ mat[:3,:3].T + mat[:3,3]


def resting_lift(r):
    # Only the demo actors have a declared reference floor. On user rigs a
    # world-space offset may be deliberate (a platform, steps, a raised stage).
    if not r.obj.get("hm_bundled_actor"): return 0.
    import bpy
    m=r.obj.matrix_world.to_3x3()
    rise=(m @ r.up).z
    if rise<=1e-6:return 0.
    minima=[]
    for ob in bpy.context.scene.objects:
        if ob.type!="MESH" or ob.hide_render or ob.find_armature()!=r.obj: continue
        pools=regions(r,ob)
        points=coords(ob.data)
        for key,idx in pools.items():
            if key.startswith("sole."):
                minima.append(float(transform(ob.matrix_world,points[idx])[:,2].min()))
    if not minima:return 0.
    lift=-min(minima)/rise
    return lift if abs(lift)<.035*r.height else 0.


def distal_cap(r,ob,idx,s):
    v=r.obj.matrix_world.to_3x3() @ (r.point("index3."+s)-r.point("index2."+s))
    points=transform(ob.matrix_world,coords(ob.data)[idx])
    depth=points @ np.asarray(v.normalized())
    # Three adjacent samples are less sensitive to an individual tip vertex.
    return idx[np.argsort(depth)[-min(3,len(idx)):]]


def shaft_error(points,origin,target):
    ray=Vector(np.mean(points,axis=0).tolist())-origin
    if ray.length<1e-7:return None
    import math
    return math.degrees(ray.angle(Vector(target)))


def support_patch(obj):
    """Largest horizontal, coplanar face set in evaluated world space.

    Back, legs and bevels are not a proxy for the seat. Reject near-vertical
    surfaces and preserve the actual union of triangles (including cutouts).
    """
    mesh=obj.data
    mesh.calc_loop_triangles()
    triangles=np.empty((len(mesh.loop_triangles),3),np.int32)
    mesh.loop_triangles.foreach_get("vertices",triangles.ravel())
    xyz=transform(obj.matrix_world,coords(mesh))[triangles]
    if not len(xyz):return None
    area=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    flat=(np.abs(area[:,2])>.99999*np.linalg.norm(area,axis=1))&(np.abs(area[:,2])>1e-12)
    if not np.any(flat):return None
    levels,indices=np.unique(np.round(xyz[flat,:,2].mean(axis=1),6),return_inverse=True)
    total=np.bincount(indices,weights=np.abs(area[flat,2]))
    k=np.flatnonzero(total>=total.max()*.97)[-1]
    top=xyz[flat][indices==k]
    if len(top)>4096:return None
    return float(top[:,:,2].mean()),top[:,:,:2]


def inside_patch(xy,triangles):
    mask=np.zeros(len(xy),dtype=bool)
    for tri in triangles:
        a,b,c=tri
        lo=tri.min(axis=0)-1e-7
        hi=tri.max(axis=0)+1e-7
        choose=np.flatnonzero((~mask)&(xy[:,0]>=lo[0])&(xy[:,1]>=lo[1])&(xy[:,0]<=hi[0])&(xy[:,1]<=hi[1]))
        if not len(choose):continue
        u,v=b-a,c-a
        determinant=u[0]*v[1]-u[1]*v[0]
        if abs(determinant)<1e-12:continue
        d=xy[choose]-a
        s=(d[:,0]*v[1]-d[:,1]*v[0])/determinant
        t=(d[:,1]*u[0]-d[:,0]*u[1])/determinant
        mask[choose]=(s>=-1e-7)&(t>=-1e-7)&(s+t<=1.0000001)
    return mask


def clipped_lowest(subject,plane):
    """Clip an XYZ triangle against the three vertical faces of a support prism."""
    a,b,c=plane
    sign=1 if (b[0]-a[0])*(c[1]-a[1])>(b[1]-a[1])*(c[0]-a[0]) else -1
    polygon=list(subject)
    for start,end in ((a,b),(b,c),(c,a)):
        if not polygon:return float("inf")
        x,y=end-start
        out=[]
        prev=polygon[-1]
        d0=sign*(x*(prev[1]-start[1])-y*(prev[0]-start[0]))
        for cur in polygon:
            d1=sign*(x*(cur[1]-start[1])-y*(cur[0]-start[0]))
            if (d1>=0)!=(d0>=0):out.append(prev+(cur-prev)*(d0/(d0-d1)))
            if d1>=0:out.append(cur)
            prev,d0=cur,d1
        polygon=out
    return min((v[2] for v in polygon),default=float("inf"))


def seat_distance(points,patch,indices=None):
    z,tri=patch
    mask=inside_patch(points[:,:2],tri)
    low=points[mask,2].min() if mask.any() else float("inf")
    if indices is not None and len(indices):
        # All three vertices may lie beyond the rim while the cloth between
        # them passes through the seat. Clip the triangles that could lower the minimum.
        xyz=points[indices]
        floor=xyz[:,:,2].min(axis=1)
        shortlist=np.flatnonzero(floor<low-1e-8)
        if len(shortlist):
            sub=xyz[shortlist]
            lo=sub[:,:,:2].min(axis=1)
            hi=sub[:,:,:2].max(axis=1)
            for plane in tri:
                hits=np.flatnonzero((floor[shortlist]<low-1e-8)&np.all(hi>=plane.min(axis=0),axis=1)&np.all(lo<=plane.max(axis=0),axis=1))
                for idx in hits:
                    low=min(low,clipped_lowest(sub[idx],plane))
    return float(low-z) if np.isfinite(low) else None


def measurements(r,objects):
    probes={}
    for obj in objects:
        if obj.hide_render:continue
        pools=regions(r,obj)
        parts=[k for k in pools if k in ("seat","head","torso") or k.startswith(("arm.","forearm.","hand.","palm.","thigh.","lower."))]
        if parts:
            mesh=obj.data
            mesh.calc_loop_triangles()
            indices=np.empty((len(mesh.loop_triangles),3),np.int32)
            mesh.loop_triangles.foreach_get("vertices",indices.ravel())
            for key in [*parts,*(k for k in pools if k.startswith(("index3.","thumb3.","middle3.","ring3.","pinky3.")))]:
                local=np.full(len(mesh.vertices),-1,np.int32)
                local[pools[key]]=np.arange(len(pools[key]))
                faces=local[indices]
                valid=faces[np.all(faces>=0,axis=1)]
                pools[key+"_faces"]=valid if key=="seat" else valid.tolist()
        for side in ("L","R"):
            digit="index3."+side
            if digit in pools and "index2."+side in r.names:
                pools["tip."+side]=distal_cap(r,obj,pools[digit],side)
        probes[obj.name]=pools
    return probes


class Patch:
    """A surface can intersect between sampled vertices. Build trees lazily."""
    def __init__(self,xyz,faces):
        self.xyz,self.faces=xyz,faces
        self.lo,self.hi=xyz.min(axis=0),xyz.max(axis=0)
        self.tree=None

    def bvh(self):
        if self.tree is None:
            self.tree=BVHTree.FromPolygons(self.xyz,self.faces,all_triangles=True)
        return self.tree

    def intersections(self,other):
        if (self.hi<other.lo).any() or (other.hi<self.lo).any():return 0
        return len(self.bvh().overlap(other.bvh()))


def add_surfaces(parts,pool,matrix,points):
    for name in ("hand.R","hand.L","arm.R","arm.L","forearm.R","forearm.L","head","torso","thigh.L","thigh.R","lower.L","lower.R","palm.L","palm.R"):
        faces=pool.get(name+"_faces")
        if faces:
            parts.setdefault(name,[]).append(Patch(transform(matrix,points[pool[name]]),faces))


def object_surface(obj):
    mesh=obj.data
    if not len(mesh.polygons):return None
    mesh.calc_loop_triangles()
    faces=np.empty((len(mesh.loop_triangles),3),np.int32)
    mesh.loop_triangles.foreach_get("vertices",faces.ravel())
    return Patch(transform(obj.matrix_world,coords(mesh)),faces)


def count_pairs(parts,left,right):
    return sum(a.intersections(b) for a in parts[left] for b in parts[right])


def hand_frames(frames,kind):
    return {k:sides for k,f in frames.items()
            if (sides:=sorted(s for s,x in f.get("targets",{}).items()
                              if s in ("L","R") and x.get(kind) is True))}


class HandContact:
    """Separate the saved intent from the keys and from an optional inspection request."""
    def __init__(self,kind,frames,overrides,action,sequence,missing):
        import json
        self.kind=kind
        self.frames=frames
        self.overrides=overrides
        self.saved=hand_frames(frames,kind)
        self.requested=hand_frames(overrides,kind)
        title="つまみ" if kind=="pinch" else "握り拳"
        raw=action.get("hm_"+kind+"_spec") if action else None
        if raw is not None:
            try:declared=json.loads(raw)
            except (ValueError,TypeError):declared=None
            if not declared or declared!=self.saved:
                missing.add("保存された"+title+"の保持区間がActionの記録と一致しません")
        elif self.saved or any(e.get("motion")==kind for e in sequence):
            missing.add(title+"の保持区間を照合する記録がありません")
        self.active=bool(self.saved or self.requested or raw is not None)

    def at(self,f,frame,missing):
        import math
        lo,hi=str(math.floor(f)),str(math.ceil(f))
        sides=set(self.requested.get(lo,()))&set(self.requested.get(hi,()))
        if self.frames.get(lo,{}).get("event")==self.frames.get(hi,{}).get("event"):
            sides.update(set(self.saved.get(lo,()))&set(self.saved.get(hi,())))
        for s in sorted(sides):
            if any(s in self.saved.get(k,()) and "targets" in self.overrides.get(k,{})
                   and s not in self.requested.get(k,()) for k in (lo,hi)):
                missing.add("手指の接触指示が検査設定で上書きされています "+self.kind+"."+s)
            # Never alter targets in the original frame (a shallow copy).
            frame["targets"]={**frame.get("targets",{})}
            frame["targets"][s]={**frame["targets"].get(s,{}),self.kind:True}
        return sides


def fist_readings(audit,f,side,clouds,parts,height,metres,required,missing):
    """Four distal regions approaching the palm and the thumb resting outside."""
    role="hand."+side
    for digit in ("thumb","index","middle","ring","pinky"):
        thumb=digit=="thumb"
        regions=("index","middle") if thumb else ("palm",)
        required["fist_gap"]+=1
        tip=clouds.get(digit+"3."+side,())
        if len(tip)!=1 or any((side,k) not in parts for k in regions):
            missing.add(role+" 拳の指と掌の面を特定できません "+digit)
            continue
        nearest=None
        for k in regions:
            for _,patch,_ in parts[side,k]:
                tree=patch.bvh()
                for pt in tip[0].xyz*1000.:
                    distance=tree.find_nearest(pt)[3]
                    if distance is not None and (nearest is None or distance<nearest):nearest=distance
        if nearest is None:
            missing.add(role+" 拳の間隔を測定できません "+digit)
        else:
            tolerance=height*(.0026 if thumb else .00365)
            audit.record("fist_gap",f,role,nearest*.001*metres,tolerance*metres,"m",component=digit)


def pinch_readings(audit,f,side,clouds,metres,missing):
    """Measure the two terminal skins. A coincident marker does not prove contact."""
    role="hand."+side
    a,b=(clouds.get(d+"3."+side) for d in ("thumb","index"))
    if not a or not b:
        missing.add(role+" つまむ指の末節の面が不足")
        return
    if len(a)!=1 or len(b)!=1:
        missing.add(role+" つまむ指に複数の表面があり、対象を特定できません")
        return
    thumb,index=a[0],b[0]
    audit.record("pinch_cross",f,role,thumb.intersections(index),0,"triangle_pairs")
    best=None
    for source,target in ((thumb,index),(index,thumb)):
        tree=target.bvh()
        for point in source.xyz:
            d=tree.find_nearest(point)[3]
            if d is not None and (best is None or d<best):best=d
    if best is None:
        missing.add(role+" 末節間の距離が計測できません")
    else:
        audit.record("pinch_surface",f,role,best*metres,.0035,"m")


def cup_frames(frames):
    """Integer holds explicitly authored for the supplied five-digit cup poses only."""
    holds={}
    for k,frame in frames.items():
        if not (frame.get("calibrated_pickup") or frame.get("calibrated_hold")):continue
        targets={s:t['grasp_object'] for s,t in frame.get('targets',{}).items()
                 if s in ('L','R') and isinstance(t,dict) and t.get('grasp_object')}
        if targets:holds[k]=targets
    return holds


def grasp_distances(groups,side,patch,names=("thumb","digits")):
    """World distances to the surface. These do not imply a force-closed grip."""
    tree=patch.bvh()
    for name in names:
        minimum=None
        for points in groups.get(name+"."+side,()):
            for point in points:
                distance=tree.find_nearest(tuple(point))[3]
                if distance is not None and (minimum is None or distance<minimum):minimum=distance
        yield name,minimum


def reference_floor(probes):
    """Use the unchanged binding mesh as a relative datum when no floor was declared."""
    import bpy
    z=[]
    for name,parts in probes.items():
        obj=bpy.context.scene.objects[name]
        xyz=coords(obj.data)
        for key,ids in parts.items():
            if key.startswith("sole."):
                z.append(float(transform(obj.matrix_world,xyz[ids])[:,2].min()))
    return min(z) if z else None


def observation(r,probes,graph,patch=None):
    """Aggregate all visible clothing layers instead of reporting each layer as a shoe."""
    import bpy
    result={}
    for name,pools in probes.items():
        obj=bpy.context.scene.objects[name]
        evaluated=obj.evaluated_get(graph)
        if len(evaluated.data.vertices)!=len(obj.data.vertices):continue
        xyz=coords(evaluated.data)
        for side in ("L","R"):
            key="sole."+side
            if key in pools:
                z=float(transform(evaluated.matrix_world,xyz[pools[key]])[:,2].min())
                result[key]=min(result.get(key,float("inf")),z)
        if patch and "seat" in pools:
            distance=seat_distance(transform(evaluated.matrix_world,xyz[pools["seat"]]),patch,pools.get("seat_faces"))
            if distance is not None:result["seat"]=min(result.get("seat",float("inf")),distance)
    return result


def fit_supports(r,scene,meta,limit=3):
    """Feedback from deformed geometry to FK keys on a newly generated take.
    Move the pelvis, never the chair. Preserve the horizontal ankle goals and
    foot attitudes while solving both legs. Only the sample floor is known.
    """
    import bpy
    from animation import evaluated_pose,write_rotation
    from controls import foot_lock
    from rig import SIDES
    bundled=r.obj.get("hm_bundled_actor")
    seated=any(x["motion"] in ("sit","rise") and x.get("object") for x in meta["sequence"])
    if not (bundled or seated):return
    visible=[o for o in scene.objects if o.type=="MESH" and not o.hide_render and o.find_armature()==r.obj]
    probes=measurements(r,visible)
    if not probes:return
    passes=[]
    for attempt in range(limit):
        pending=[]
        anchors={}
        for tick in range(2*scene.frame_start,2*scene.frame_end+1):
            f=tick//2
            frame=meta["frames"][str(f)]
            if tick%2:
                if frame["motion"] not in ("walk","run","sit","rise"):continue
                other=meta["frames"][str(f+1)]
                if frame["event"]!=other["event"]:continue
                frame=dict(frame,contacts=set(frame["contacts"])&set(other["contacts"]))
                frame["phase"]=.5*(frame["phase"]+other["phase"])
                f+=.5
            item=meta["sequence"][frame["event"]]
            seat=item.get("object") if frame["motion"] in ("sit","rise") else None
            if not seat and not bundled:continue
            scene.frame_set(int(f),subframe=f%1)
            graph=bpy.context.evaluated_depsgraph_get()
            arm=r.obj.evaluated_get(graph)
            pose=evaluated_pose(r,arm)
            planar={}
            if frame["motion"] in ("walk","run"):
                for s in frame["contacts"]:
                    role="toe."+s if "toe."+s in r.names else "foot."+s
                    if tick%2 and s in anchors:
                        v=anchors[s]-pose.point(role)
                        v-=r.up*v.dot(r.up)
                        if v.length>.0001*r.height:planar[s]=v
                    elif not tick%2:anchors[s]=pose.point(role).copy()
            world=arm.matrix_world.to_3x3()
            inv=world.inverted()
            h=(world @ r.up).length*r.height
            patch=None
            if seat and scene.objects[seat].type=="MESH":
                patch=support_patch(scene.objects[seat].evaluated_get(graph))
            measured=observation(r,probes,graph,patch)
            z=0.
            if "seat" in measured:
                # Close the last gap at the seated endpoint, otherwise keep
                # the body above the top even if cloth moves across the rim.
                phase=frame["phase"] if frame["motion"]=="sit" else 1-frame["phase"]
                dz=.00030*h-measured["seat"]
                if -.02*h<dz<.085*h:
                    z=max(0.,dz) if phase<.995 else dz
            feet={}
            for s in SIDES:
                key="sole."+s
                if key not in measured or not bundled: continue
                dy=.00028*h-measured[key]
                if s not in frame["contacts"] or dy<-.025*h:dy=max(0.,dy)
                if abs(dy)>.06*h:continue
                feet[s]=dy
            if not planar and max(abs(z),max(map(abs,feet.values()),default=0.))<.00012*h:continue
            ankle={s:(pose.point("foot."+s).copy(),pose.delta("foot."+s).copy()) for s in SIDES}
            if z:
                hip=r.names["hips"]
                pose.loc[hip]+=(pose.parent_delta("hips")@r.rot[hip]).inverted() @ (inv@Vector((0,0,z)))
                pose.cache.clear()
            for s,(point,rotation) in ankle.items():
                if z or s in planar or abs(feet.get(s,0.))>.00012*h:
                    goal=point+inv@Vector((0,0,feet.get(s,0.)))
                    if s in planar:goal+=planar[s]
                    foot_lock(pose,s,goal,rotation,preserve_bend=True)
            pending.append((f,pose,z))
        if not pending:break
        passes.append(len(pending))
        for f,pose,z in pending:
            scene.frame_set(int(f),subframe=f%1)
            if z:
                hip=r.obj.pose.bones[r.names["hips"]]
                hip.location=pose.loc[hip.name]
                hip.keyframe_insert(data_path="location",frame=f,group=hip.name)
            for side in SIDES:
                for part in ("thigh","shin","foot"):
                    bone=r.obj.pose.bones[r.names[part+"."+side]]
                    # Remain on the same quaternion hemisphere as this frame's original key.
                    write_rotation(bone,pose.q[bone.name],f,{bone.name:bone.rotation_quaternion.copy()})
    return {"passes":passes,"measured_meshes":list(probes)}


class SoleTrack:
    """Track each material vertex only while it stays within the floor band.

    The marker on the foot bone can be stationary while a shoe or toes slide.
    A per-vertex start time lets a heel roll off without freezing the toe box.
    No contact labels are needed for a near-floor observation.
    """
    def __init__(self,floor,metres):
        self.floor=floor
        self.metres=metres
        self.state={}
        self.counts={s:dict(visible=0,near=0,tracked=0,unmarked=0)for s in ("L","R")}

    def heights(self,mesh_data,probes,graph):
        """For unlabelled frames infer support from the evaluated shoe, never a raised toe marker."""
        heights={}
        for obj,count,*_ in mesh_data:
            pool=probes.get(obj.name,{})
            if obj.hide_render or not ("sole.L" in pool or "sole.R" in pool):
                continue
            evaluated=obj.evaluated_get(graph)
            if len(evaluated.data.vertices)!=count:
                continue  # The surface pass reports the topology change.
            points=coords(evaluated.data)
            for side in self.counts:
                indices=pool.get("sole."+side)
                if indices is None or not len(indices):continue
                z=float(transform(evaluated.matrix_world,points[indices])[:,2].min())-self.floor
                if np.isfinite(z):heights[side]=min(z,heights.get(side,z))
        return heights

    def sample(self,audit,frame,side,parts,support,missing):
        key="foot."+side
        counts=self.counts[side]
        if not parts:
            missing.add("床付近の頂点を追跡する足のメッシュが不足 "+key)
        else:counts["visible"]+=1
        current=set()
        nearby=False
        peak=None
        for name,indices,points in parts:
            token=(side,name)
            if not np.isfinite(points).all():
                missing.add("足の表面に有限でない座標 "+name)
                continue
            current.add(token)
            on=np.abs((points[:,2]-self.floor)*self.metres)<=.002
            nearby|=bool(on.any())
            if token not in self.state:
                self.state[token]=(np.zeros(len(on),bool),np.zeros(len(on)),np.empty((len(on),2)))
            previous,since,origin=self.state[token]
            both=previous&on
            if both.any():
                ids=np.flatnonzero(both)
                values=np.linalg.norm(points[ids,:2]-origin[ids],axis=1)*self.metres*1000
                i=int(np.argmax(values))
                if peak is None or values[i]>peak[0]:
                    j=ids[i]
                    peak=(float(values[i]),name,int(indices[j]),float(since[j]))
            enter=on&~previous
            since[enter]=frame
            origin[enter]=points[enter,:2]
            previous[:]=on
        for token in list(self.state):
            if token[0]==side and token not in current:del self.state[token]
        if nearby:counts["near"]+=1
        if peak is not None:
            counts["tracked"]+=1
            if not support:counts["unmarked"]+=1
            value,name,index,first=peak
            audit.record("sole_patch",frame,key,value,5.,"mm",mesh=name,vertex=index,
                         anchor_frame=first,authored_contact=support)

    def finish(self,explicit,expected,missing):
        for s,c in self.counts.items():
            if (explicit or s in expected) and not c["tracked"]:
                missing.add("床付近で連続して測れる頂点がない foot."+s)
