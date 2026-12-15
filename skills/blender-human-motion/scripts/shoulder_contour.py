"""Chest-relative contour of two independently skinned shoulder caps.

A narrow notch can exist even when the two pieces still touch. Work with
edges of the actual islands, not a skeleton or a screen-space bounding box.
"""
import numpy as np
from contact import transform,coords

SIDES=("L","R")


def _islands(n,edges):
    parent=np.arange(n)
    # Resolve connected components without depending on polygon/edge order.
    while True:
        u,v=parent[edges].T
        mask=u!=v
        if not np.any(mask):return parent
        np.minimum.at(parent,np.maximum(u[mask],v[mask]),np.minimum(u[mask],v[mask]))
        while not np.array_equal(parent,parent[parent]):
            parent=parent[parent]


def find_caps(r,objects):
    """Identify a rigid segmented figure conservatively. Ignore continuous skins."""
    roles=[k+"."+s for s in SIDES for k in ("clavicle","upper_arm","forearm","hand")]
    if not all(k in r.names for k in roles+["chest"]):return
    meshes=[o for o in objects if o.type=="MESH" and o.find_armature()==r.obj]
    if len(meshes)!=1:return
    ob=meshes[0]
    if (ob.hide_render or ob.hide_viewport or ob.data.shape_keys or len(ob.modifiers)!=1
            or ob.modifiers[0].type!="ARMATURE" or ob.modifiers[0].object!=r.obj
            or not ob.modifiers[0].show_viewport or not ob.modifiers[0].show_render):
        return
    if r.obj.animation_data and r.obj.animation_data.drivers:return
    for s in SIDES:
        collar,arm,fore,hand=[r.obj.pose.bones[r.names[k+"."+s]] for k in ("clavicle","upper_arm","forearm","hand")]
        if (arm.parent!=collar or fore.parent!=arm or hand.parent!=fore or arm.bone.use_connect
                or not arm.bone.use_local_location or arm.bone.inherit_scale!="FULL"
                or any(arm.lock_location) or any(b.constraints or any(b.lock_rotation)
                    or any(abs(t-1)>1.e-5 for t in b.scale) for b in (collar,arm,fore,hand))):
            return
    mesh=ob.data
    if not len(mesh.edges) or len(mesh.vertices)>100000:return
    edges=np.empty((len(mesh.edges),2),np.int32)
    mesh.edges.foreach_get("vertices",edges.ravel())
    owners=_islands(len(mesh.vertices),edges)
    if len(np.unique(owners))<3:return
    watched={r.names[k]:k for k in roles+["chest"]}
    labels={g.index:watched.get(g.name) for g in ob.vertex_groups}
    hit={}
    for v in mesh.vertices:
        for g in v.groups:
            if g.weight>.15 and labels.get(g.group):
                hit.setdefault(owners[v.index],set()).add(labels[g.group])
    body=[j for j,bones in hit.items() if {"chest","clavicle.L","clavicle.R"}<=bones
          and not any(k in bones for k in ("upper_arm.L","upper_arm.R"))]
    points=transform(r.obj.matrix_world.inverted()@ob.matrix_world,coords(mesh))
    span=(r.point("upper_arm.L")-r.point("upper_arm.R")).length
    base=min(r.point("upper_arm."+s).dot(r.up) for s in SIDES)
    body=[j for j in body if np.ptp(points[owners==j]@np.asarray(r.left))>.5*span
          and np.max(points[owners==j]@np.asarray(r.up))>=base]
    if len(body)!=1:return
    caps={}
    for s in SIDES:
        a="upper_arm."+s
        keys=[i for i,bones in hit.items() if bones=={a,"clavicle."+s}]
        if len(keys)!=1:return
        ids=np.flatnonzero(owners==keys[0])
        length=(r.point("forearm."+s)-r.point(a)).length
        dist=np.linalg.norm(points[ids]-np.asarray(r.point(a)),axis=1)
        if len(ids)<12 or length<=1.e-7 or dist.max()>.85*length or dist.min()>.40*length:return
        caps[s]=keys[0]
    # Exclude head/neck and their boundary edges even when the head
    # shares the torso island. A tilted chin is not the sleeve outline.
    top={r.names.get("head"),r.names.get("neck")}
    skip=np.array([any(ob.vertex_groups[g.group].name in top and g.weight>.15
                       for g in v.groups) for v in mesh.vertices],dtype=bool)
    select=np.isin(owners[edges[:,0]],[body[0],*caps.values()]) & ~np.any(skip[edges],axis=1)
    return ob,edges[select],owners,body[0],caps


def ridge(edges,xz,grid,lower=-.4):
    """Interpolate projected segments, taking the topmost crossing at each lateral station."""
    a,b=xz[edges].transpose(1,0,2)
    dx=b[:,0]-a[:,0]
    use=((np.abs(dx)>1.e-8)&(np.maximum(a[:,0],b[:,0])>=grid[0])&
         (np.minimum(a[:,0],b[:,0])<=grid[-1])&(np.maximum(a[:,1],b[:,1])>lower))
    if not use.any():return np.full(len(grid),-np.inf)
    a,b=a[use],b[use]
    if len(grid)>128:
        # Sorted lateral stations. Only materialise crossings, not the
        # product of every mesh edge and every station.
        lo=np.searchsorted(grid,np.minimum(a[:,0],b[:,0]))
        hi=np.searchsorted(grid,np.maximum(a[:,0],b[:,0]),side='right')
        widths=hi-lo
        seg=np.repeat(np.arange(len(a)),widths)
        idx=lo[seg]+np.arange(len(seg))-(np.cumsum(widths)-widths)[seg]
        value=a[seg,1]+(grid[idx]-a[seg,0])/dx[use][seg]*(b[seg,1]-a[seg,1])
        out=np.full(len(grid),-np.inf)
        np.maximum.at(out,idx,value)
        return out
    t=(grid[:,None]-a[:,0])/dx[use]
    return np.max(np.where((t>=0)&(t<=1),a[:,1]+t*(b[:,1]-a[:,1]),-np.inf),axis=1)


def sleeve_attachment(r,p,world,parts,side,metres,entry,f):
    """Separate garments can extend past the cap window. Measure in the
    moving chest frame. A distal touch alone cannot connect a shoulder."""
    root=world@p.point("upper_arm."+side)
    length=(world@p.point("forearm."+side)-root).length
    contacts=0
    for patch in parts["arm."+side]:
        for body in parts["torso"]:
            hits=patch.bvh().overlap(body.bvh())
            if hits:
                ids=np.asarray(patch.faces)[np.asarray(hits)[:,0]]
                dist=np.linalg.norm(patch.xyz[ids].mean(axis=1)-np.asarray(root),axis=1)
                contacts+=int(np.count_nonzero(dist<=length))
    rot=p.delta("chest")
    mat=world.to_3x3()
    axes=np.array([(mat@(rot@r.left)).normalized(),(mat@(rot@r.up)).normalized()]).T
    if side=="R":axes[:,0]*=-1
    a,b=r.point("upper_arm.L"),r.point("upper_arm.R")
    radius=(mat@(rot@(a-b))).length*.5
    origin=np.asarray(world@(p.point("chest")+rot@((a+b)*.5-r.point("chest"))))
    if radius<=1.e-8:return contacts
    grid=np.linspace(.40,2.40,641)
    k=16 # same 5% interval as the cap test
    def surface(patches):
        top=np.full(len(grid),-np.inf)
        for patch in patches:
            edges=np.asarray(patch.faces)[:,[0,1,1,2,2,0]].reshape(-1,2)
            height=ridge(edges,((patch.xyz-origin)@axes)/radius,grid,-1.2)
            np.maximum(top,height,out=top)
        return top
    torso=surface(parts["torso"])
    arm=surface(parts["arm."+side])
    top=np.maximum(torso,arm)
    # No extrapolation across a gap or a hidden change of ownership.
    ids=np.flatnonzero((torso[:-k]>=arm[:-k]) & (torso[k:]<arm[k:]) &
                       np.isfinite(torso[:-k]) & np.isfinite(arm[k:]))
    ids=[i for i in ids if np.isfinite(top[i:i+k+1]).all()]
    if ids:
        step=float(max(abs(top[i+k]-top[i]) for i in ids)*radius*metres*1000)
        entry["visible_samples"]=entry.get("visible_samples",0)+1
        if entry.get("join_mm",-1.)<step:
            entry.update(join_mm=step,join_frame=f)
    else:
        entry["occluded_or_missing"]=entry.get("occluded_or_missing",0)+1
    return contacts


def measure_notch(top):
    # A step over 5% of half the shoulder span, and a concavity compared
    # with a chord across the join. An inclined straight line has no notch.
    if not np.isfinite(top).all():return
    k=(len(top)-1)//14
    depth=max(float(np.max(.5*(top[:-2*i]+top[2*i:])-top[i:-i])) for i in (k,2*k,3*k))
    step=float(np.max(np.abs(top[k:]-top[:-k])))
    return max(0.,depth),step


def measure_join(torso,cap):
    """Only intervals straddling a change of visible surface at the join."""
    top=np.maximum(torso,cap)
    if not np.isfinite(top).all():return
    outside=cap>torso
    k=(len(top)-1)//14
    seam=outside[:-k]!=outside[k:]
    if not np.any(seam):return
    return float(np.max(np.abs(top[k:]-top[:-k])[seam]))


class Contour:
    def __init__(self,r,parts,scale):
        self.obj,edges,owners,body,caps=parts
        self.axes=np.array([r.left,r.up]).T
        self.radius=.5*(r.point("upper_arm.L")-r.point("upper_arm.R")).length
        self.unit=self.radius*scale*1000
        self.centre=(r.point("upper_arm.L")+r.point("upper_arm.R"))*.5-r.point("chest")
        self.grid=np.linspace(.55,1.25,1793)
        self.torso=edges[owners[edges[:,0]]==body]
        self.shell={s:edges[owners[edges[:,0]]==caps[s]] for s in SIDES}
        self.data={s:dict(samples=0,notch_mm=0.,step_mm=0.,join_mm=0.,mean_notch_mm=0.) for s in SIDES}

    def sample(self,pts,matrix,p,world,f):
        if self.radius<=1.e-7:return
        local=transform(world.inverted()@matrix,pts)
        rot=p.delta("chest")
        local-=np.array(p.point("chest")+rot@self.centre)
        xz=(local@np.array(rot.to_matrix())@self.axes)/self.radius
        for s,sign in zip(SIDES,(1,-1)):
            pos=xz*[sign,1]
            torso=ridge(self.torso,pos,self.grid)
            shell=ridge(self.shell[s],pos,self.grid)
            metric=measure_notch(np.maximum(torso,shell))
            join=measure_join(torso,shell)
            if metric is None or join is None:continue
            d=self.data[s]
            d["samples"]+=1
            for k,v in zip(("notch","step","join"),(*metric,join)):
                mm=float(v*self.unit)
                if mm>d[k+"_mm"]:
                    d[k+"_mm"]=mm
                    d[k+"_frame"]=f
                if k=="notch":
                    d["mean_notch_mm"]+=(mm-d["mean_notch_mm"])/d["samples"]


def improved(before,after,reference=None):
    # A steep outer slope can dominate the maximum difference. Compare
    # the seam itself against the already valid, unshifted alternative.
    if reference is not None:
        count=after.get("coverage",{}).get("sample_count",0)
        if not count or count!=reference.get("coverage",{}).get("sample_count"):return False
        prior=reference.get("shoulder_contour",{})
        now=after.get("shoulder_contour",{})
        for side in SIDES:
            for table in (prior,now):
                row=table.get(side,{})
                if row.get("samples")!=count or any(
                        not np.isfinite(row.get(k,np.nan)) or row[k]<0
                        for k in ("notch_mm","mean_notch_mm","join_mm")):return False
            if (now[side]["notch_mm"]>prior[side]["notch_mm"] or
                    now[side]["mean_notch_mm"]>.90*prior[side]["mean_notch_mm"]):return False
        if max(now[s]["join_mm"] for s in SIDES)>max(prior[s]["join_mm"] for s in SIDES):
            return False
    left=before.get("shoulder_contour",{})
    right=after.get("shoulder_contour",{})
    count=before.get("coverage",{}).get("sample_count",0)
    if not count or count!=after.get("coverage",{}).get("sample_count"):return False
    for s in SIDES:
        old,new=left.get(s),right.get(s)
        if not old or not new or old.get("samples")!=count or new.get("samples")!=count:
            return False
        if any(not np.isfinite(d.get(k,np.nan)) or d[k]<0 for d in (old,new)
               for k in ("notch_mm","step_mm","mean_notch_mm")) or old["mean_notch_mm"]<=0:
            return False
        if (new["notch_mm"]>old["notch_mm"] or new["step_mm"]>old["step_mm"]
                or new["mean_notch_mm"]>.90*old["mean_notch_mm"]):
            return False
    return True


def peak(report,metric):
    rows=report.get("shoulder_contour",{})
    count=report.get("coverage",{}).get("sample_count",0)
    if not count or any(rows.get(s,{}).get("samples")!=count for s in SIDES):return np.inf
    values=[rows[s].get(metric,np.nan) for s in SIDES]
    return max(values) if all(np.isfinite(v) and v>=0 for v in values) else np.inf


def smoother(previous,proposal):
    """Second pass: never trade a better slope for a deeper notch or seam."""
    if previous["coverage"]["sample_count"]!=proposal["coverage"]["sample_count"]:return False
    for key in ("notch_mm","join_mm","step_mm","mean_notch_mm"):
        old,new=peak(previous,key),peak(proposal,key)
        if not np.isfinite([old,new]).all() or new>old:return False
    return peak(proposal,"step_mm")<peak(previous,"step_mm")


def slope_trials(report,motion,knee):
    # Seeds from the segmented-shoulder benchmark. Order by gesture,
    # never by character or mesh name. All are relative to arm length.
    # upper spread, axial roll, shoulder drop/yaw, inset, lift, distal spread
    balanced=(.16903,-3.74683,4.52931,-5.14827,.03203,.00931,.00419)
    quiet=(.14266,-.41954,8.97858,-6.98892,.02193,.01569,.04493)
    groups={
        "breathe":[quiet],
        "weight":[(0.13984, -0.6521, 8.79655, -6.68754, 0.0234, 0.01577, 0.044),
                  (0.13214, -1.02032, 9.85261, -6.70956, 0.02233, 0.01796, 0.02571),quiet],
        "tilt":[(.1469,-.14132,9.95371,-6.49972,.02513,.0183,.0193),quiet],
        "fidget":[(.25494,-16.54069,4.13008,-6.00382,.02482,.00237,-.02741),
                  (.26587,2.36432,5.12247,-7.25663,.02115,-.00842,-.0003),balanced],
        "laugh":[(.22438,-9.6662,4.08305,-7.88592,.01781,-.00019,.03633),balanced]}
    length=min(report["body_profile"]["sides"][s]["arm_m"] for s in SIDES)
    for width,roll,drop,yaw,inset,rise,distal in groups.get(motion,[balanced]):
        yield dict(cap=(length*inset,length*rise),outward=width,forearm_out=distal,
                   arm_roll=roll,shoulder_drop=drop,shoulder_yaw=yaw,
                   extension=.978 if knee else .996)


def cap_trials(r,report,knee):
    if not report.get("shoulder_contour") or report.get("hand_attachments"):return
    if any(r.obj.pose.bones[r.names["upper_arm."+s]].location.length>1.e-7 for s in SIDES):return
    profile=report["body_profile"]
    length=min(profile["sides"][s]["arm_m"] for s in SIDES)
    # Local offsets belong to the generated take. Never change the rest
    # pose, scale, weights, surface geometry or keys on an input take.
    for width,roll,drop,yaw,inset,rise in (
            (.137,-2.,6.65,-6.68,.024,.008),
            (.15,20.,-1.,-3.,.047,-.015),
            (.131,20.,-1.,-3.,.047,-.015),
            (.15,20.,-1.,0.,.061,-.015),
            (.085,20.,4.,0.,.060,0.),
            (.085,20.,0.,0.,.060,-.012),
            (.135,20.,-4.,0.,.052,-.012),
            (.135,20.,-4.,0.,.060,0.),
            (.135,12.,0.,-5.,.044,0.),
            (.07,14.,0.,0.,.058,.012)):
        yield dict(cap=(length*inset,length*rise),outward=width,forearm_out=.025,
                   arm_roll=roll,shoulder_drop=drop,shoulder_yaw=yaw,
                   extension=.978 if knee else .996)
