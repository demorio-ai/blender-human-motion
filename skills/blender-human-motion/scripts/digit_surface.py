"""Opt-in digit and palm intersections using the evaluated triangle topology."""
import json
from collections import Counter
from itertools import combinations
import numpy as np

from contact import Patch, transform

NAMES = ("palm","thumb","index","middle","ring","pinky")
PAIRS = tuple(combinations(NAMES,2))


def labels(pool,n):
    """Highest-weight bone assignment. -1 means that the vertex has no hand label."""
    sides = {}
    for side in ("L","R"):
        if "hand."+side not in pool:
            continue
        tags = np.full(n,-1,np.int8)
        for i,k in enumerate(NAMES):
            tags[pool.get(k+"."+side,[])] = i
        sides[side] = tags
    return sides


def patches(points,tri,tags):
    # Require a majority on each triangle, including the edge of the finger web.
    # Preserve original indices to exclude adjacent triangles on the same mesh.
    abc = np.sort(tags[tri],axis=1)
    valid = (abc[:,0]==abc[:,1]) | (abc[:,1]==abc[:,2])
    result = {}
    for j,k in enumerate(NAMES):
        rows = tri[valid & (abc[:,1]==j)]
        if len(rows):
            ids,local = np.unique(rows.ravel(),return_inverse=True)
            result[k] = (Patch(points[ids],local.reshape(-1,3)),rows)
    return result


def collect(parts,obj,mesh,coords,matrix,tags,reference=None,missing=None):
    if not tags:
        return
    if reference is not None and topology(mesh)!=reference.topology.get(obj):
        missing.add("手の面構成が変化 "+obj.name)
        return
    mesh.calc_loop_triangles()
    tri = np.empty((len(mesh.loop_triangles),3),dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices",tri.ravel())
    points = transform(matrix,coords)*1000.
    parts.setdefault("_points",{})[obj.name_full]=points
    for side,ids in tags.items():
        for zone,patch in patches(points,tri,ids).items():
            parts.setdefault((side,zone),[]).append((obj,*patch))


def intersected_faces(a,b):
    ob,x,ix = a
    other,y,iy = b
    if (x.hi<y.lo).any() or (y.hi<x.lo).any():
        return ()
    hits = x.bvh().overlap(y.bvh())
    if hits and ob==other:
        i,j = np.asarray(hits,dtype=np.int32).T
        shared = (ix[i,:,None]==iy[j,None,:]).any(axis=(1,2))
        hits=zip(i[~shared],j[~shared])
    # Compare the same triangles, never just the number of hits in each zone.
    return [(ob,tuple(sorted(ix[i])),other,tuple(sorted(iy[j]))) for i,j in hits]


def intersections(a,b):
    return len(intersected_faces(a,b))


def face_counts(left,right):
    return Counter(pair for a in left for b in right for pair in intersected_faces(a,b))




# Linear measurement precision in mm. Unchanged surface pairs are still reported.
# This tolerance is for comparing candidate corrections, never for erasing contact.
CHANGE_MM = .005


def _keys(ob, ids, other, indices):
    left = (ob.name_full, tuple(map(int, ids)))
    right = (other.name_full, tuple(map(int, indices)))
    return (left, right) if left <= right else (right, left)


def _folds(groups):
    hits = Counter()
    for ob, patch, indices in groups:
        tree = patch.bvh()
        pairs = tree.overlap(tree)
        if not pairs:
            continue
        a,b = np.sort(np.asarray(pairs,dtype=np.int32),axis=1).T
        mask = (a!=b) & ~(indices[a,:,None]==indices[b,None,:]).any(axis=(1,2))
        for i,j in set(zip(a[mask],b[mask])):
            hits[ob,tuple(sorted(indices[i])),ob,tuple(sorted(indices[j]))] += 1
    return hits


def folded_pairs(groups):
    return sum(_folds(groups).values())


def _slice_geometry(xyz,normals,offsets):
    """Project both clipped triangles onto their shared line in millimetres.

    Nearly parallel planes can amplify a sub-micron vertex change. Both
    endpoint positions are relative to vertex 0 and a consistently oriented
    line, so rigid translation and rotation do not move the interval.
    """
    direction=np.cross(normals[0],normals[1])
    size=np.linalg.norm(direction,axis=1)
    stable=size>1.e-9
    direction/=np.where(stable,size,1.)[:,None]
    dots=np.einsum("ijk,ik->ij",xyz-xyz[:,:1],direction)
    def bounds(d,h):
        y=np.roll(h,-1,axis=1)
        end=np.roll(d,-1,axis=1)
        crossing=(h*y<0)
        t=np.divide(h,h-y,out=np.zeros_like(h),where=crossing)
        values=d+t*(end-d)
        mask=crossing|(np.abs(h)<1.e-8)
        return np.min(np.where(mask,values,np.inf),axis=1),np.max(np.where(mask,values,-np.inf),axis=1)
    lo1,hi1=bounds(dots[:,:3],offsets[1])
    lo2,hi2=bounds(dots[:,3:],offsets[0])
    lo,hi=np.maximum(lo1,lo2),np.minimum(hi1,hi2)
    measured=stable & np.isfinite(lo) & np.isfinite(hi) & (hi+1.e-6>=lo)
    return np.column_stack([np.where(measured,np.maximum(hi-lo,0.),0.),
                            np.where(measured,lo,0.),np.where(measured,hi,0.),measured])


def _descriptors(parts,hits,metres):
    """Rigid-invariant six-vertex geometry and orientation. No inferred penetration depth."""
    if not hits:
        return {}
    coords = parts["_points"]
    lookup = {}
    for ob,x,other,y in hits:
        a,b = _keys(ob,x,other,y)
        token = json.dumps([a,b],ensure_ascii=False,separators=(",",":"))
        lookup[token] = (a,b)
    xyz = np.asarray([[coords[name][list(ids)] for name,ids in pair] for pair in lookup.values()],
                     dtype=np.float64).reshape(-1,6,3)*metres
    i,j = np.triu_indices(6,k=1)
    segments = np.linalg.norm(xyz[:,i]-xyz[:,j],axis=2)
    # A reflection can preserve all 15 distances. Keep signed vertex offsets
    # from both ordered face planes as well. Degenerate faces are unresolved.
    offsets,normals = [],[]
    for a,b in ((0,3),(3,0)):
        n = np.cross(xyz[:,a+1]-xyz[:,a],xyz[:,a+2]-xyz[:,a])
        norm = np.linalg.norm(n,axis=1)
        if np.any(norm<1.e-10):
            raise ValueError("交差した三角形の法線を同定できません")
        normals.append(n/norm[:,None])
        offsets.append(np.einsum("ijk,ik->ij",xyz[:,b:b+3]-xyz[:,a:a+1],normals[-1]))
    values = np.column_stack([segments,*offsets,_slice_geometry(xyz,normals,offsets)])
    if not np.isfinite(values).all():
        raise ValueError("交差した三角形に有限でない座標があります")
    return dict(zip(lookup,values.round(5).tolist()))


class Reference(dict):
    """Raw topology and intersection witnesses. Never a whitelist."""
    def __init__(self,metres):
        super().__init__()
        self.metres = metres
        self.geometry = {}
        self.topology = {}


def topology(mesh):
    # Compare polygon loops, not coordinates or tessellation diagonals that may
    # change on a deforming quad. Equal vertex counts alone are insufficient.
    idx = np.empty(len(mesh.loops),dtype=np.int32)
    ends = np.empty(len(mesh.polygons),dtype=np.int32)
    mesh.loops.foreach_get("vertex_index",idx)
    mesh.polygons.foreach_get("loop_start",ends)
    return idx.tobytes(),ends.tobytes()


def raw_reference(tags,metres=1.):
    from contact import coords
    parts = {}
    raw = Reference(metres)
    for obj,labels_by_side in tags.items():
        if not labels_by_side:
            continue
        raw.topology[obj] = topology(obj.data)
        collect(parts,obj,obj.data,coords(obj.data),obj.matrix_world,labels_by_side)
    def remember(key,hits):
        raw[key] = hits
        if hits:
            try:
                raw.geometry[key] = _descriptors(parts,hits,metres)
            except ValueError:
                raw.geometry[key] = None
    for s in ("L","R"):
        for a,b in PAIRS:
            if (s,a) in parts and (s,b) in parts:
                remember((s,a,b),face_counts(parts[s,a],parts[s,b]))
        for zone in NAMES:
            groups = parts.get((s,zone))
            if groups:
                hits = _folds(groups)
                for a,b in combinations(groups,2):
                    hits.update(intersected_faces(a,b))
                remember((s,zone),hits)
    return raw


def _report(key,parts,hits,raw,missing):
    if not hits or not isinstance(raw,Reference):
        return {}
    try:
        current = _descriptors(parts,hits,raw.metres)
    except ValueError as err:
        missing.add(str(err))
        return {}
    base = raw.geometry.get(key,{})
    if base is None or key not in raw:
        missing.add("手の交差の原形を比較できません "+"/".join(key))
        return {"pair_geometry_mm":current}
    common = current.keys() & base.keys()
    changes = [max(abs(x-y) for x,y in zip(current[k][:21],base[k][:21])) for k in common]
    shifts = [abs(current[k][21]-base[k][21]) for k in common if current[k][-1] and base[k][-1]]
    unavailable = sum(not vals[-1] for vals in current.values())
    return dict(raw_pairs=sum(raw[key].values()),same_index_pairs=len(changes),
                different_index_pairs=len(current)-len(changes),pair_geometry_mm=current,
                unmeasured_lines=unavailable,max_crossing_length_change_mm=round(max(shifts),5) if shifts else None,
                deformed_pairs=sum(v>CHANGE_MM for v in changes),
                max_pair_change_mm=round(max(changes),5) if changes else None)


def altered(before,after):
    """Conservative guard for an existing warning on the same frame and region."""
    a,b = before.get("pair_geometry_mm"),after.get("pair_geometry_mm")
    # Identical counts with no measurable faces cannot establish preservation.
    if not a or not b:
        return True
    return any(k not in a or len(vals)!=len(a[k]) or not vals[-1] or not a[k][-1]
               or any(abs(x-y)>CHANGE_MM for x,y in zip(vals,a[k]))
               for k,vals in b.items())


def check_folds(audit,f,parts,required,missing,pose,reference=None,*,sides=("L","R")):
    r=audit.r
    mechanical=r.obj.get("white_figure") and r.obj.get("hm_bundled_actor")

    for side in sides:
        required["hand_fold"]+=len(NAMES)
        for zone in NAMES:
            groups=parts.get((side,zone))
            if not groups:
                missing.add("hand."+side+" の表面が不足 "+zone)
                continue
            encounters=_folds(groups)
            # A separate rigid joint shell intentionally joins the mannequin
            # palm. Only this named pair inside the designed wrist envelope
            # is a seam. Other layers, fingers and the entire skin still count.
            for a,b in combinations(groups,2):
                overlap=intersected_faces(a,b)
                hits=len(overlap)
                pair={a[0].name,b[0].name}
                role="hand."+side
                if (hits and mechanical and zone=="palm" and role in r.names and
                        pair=={"06 · Wrist."+side,"07 · Hand."+side}):
                    ball=a if a[0].name.startswith("06 ·") else b
                    wrist=r.obj.matrix_world@pose.point(role)
                    dist=np.linalg.norm(ball[1].xyz/1000.-np.asarray(wrist),axis=1).max()
                    size=r.height*max(abs(t) for t in r.obj.matrix_world.to_scale())
                    audit.record("wrist_seam",f,role,float(dist/size),.018,"height",triangle_pairs=hits)
                    if dist<=.018*size:continue
                encounters.update(overlap)
            extra=_report((side,zone),parts,encounters,reference,missing)
            audit.record("hand_fold",f,"hand."+side,sum(encounters.values()),0,"triangle_pairs",component=zone,**extra)


def check(audit,f,parts,required,missing,reference=None,*,sides=("L","R")):
    for side in sides:
        role="hand."+side
        required["digit_surface"]+=len(PAIRS)
        for a,b in PAIRS:
            left,right = parts.get((side,a)),parts.get((side,b))
            if not left or not right:
                missing.add(role+" の表面が不足 "+(a if not left else b))
                continue
            hits=face_counts(left,right)
            extra=_report((side,a,b),parts,hits,reference,missing)
            audit.record("digit_surface",f,role,sum(hits.values()),0,"triangle_pairs",component=a+"|"+b,**extra)


def idle_guard(r,sequence):
    """Leave only pre-intersecting digits at bind for an external eye-only cue."""
    if (r.obj.get("hm_bundled_actor") or not sequence or
            any(item["motion"] not in ("blink","gaze") or item.get("overlay")
                or any(item.get(key) is not None for key in ("object","target_world","palm_world","direction_world"))
                for item in sequence)):
        return {}
    import bpy
    from contact import measurements
    objects = [o for o in bpy.context.scene.objects if o.type=="MESH" and
               not o.hide_render and o.find_armature()==r.obj]
    pools = measurements(r,objects)
    tags = {o:labels(pools.get(o.name,{}),len(o.data.vertices)) for o in objects}
    raw = raw_reference(tags,bpy.context.scene.unit_settings.scale_length)
    held = {}
    for (side, *zones), pairs in raw.items():
        if not pairs:
            continue
        for zone in zones:
            if zone=="palm":
                continue
            for i in (1,2,3):
                role = f"{zone}{i}.{side}"
                if role in r.names:
                    held[r.names[role]] = role
    return held
