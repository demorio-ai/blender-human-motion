"""Reversible pose-space correctives for the demos and explicitly selected FK skins."""
import bpy
import numpy as np


def reference_skin(r):
    chosen=r.obj.get("hm_fit_skin")
    if chosen:
        obj=bpy.context.scene.objects.get(chosen)
        if obj and obj.type=="MESH" and obj.find_armature()==r.obj:
            return obj
        return None
    if r.obj.get("hm_bundled_actor") and not r.obj.get("hm_sample"):
        return max((o for o in bpy.context.scene.objects if o.type=="MESH" and
                    not o.hide_render and o.find_armature()==r.obj),
                   key=lambda o:len(o.data.vertices),default=None)
    if not r.obj.get("hm_sample"): return None
    for obj in bpy.context.scene.objects:
        if obj.type=="MESH" and (obj.get("hm_reference_skin") or obj.name=="SuperHero_Male") and obj.find_armature()==r.obj:
            return obj
    return None


def select_skin(r,name):
    obj=bpy.context.scene.objects.get(name)
    if obj is None or obj.type!="MESH" or obj.find_armature()!=r.obj or obj.hide_render:
        raise ValueError("表示中の対象リグに属する変形メッシュを指定してください")
    if r.obj.get("hm_fit_skin",name)!=name:
        raise ValueError("既存の表面補正とは別のメッシュです。元ファイルから開始してください")
    if obj.data.users>1 or obj.data.library or obj.library:
        raise ValueError("共有中のメッシュです。独立した複製を指定してください")
    if any(m.type not in ("ARMATURE","CORRECTIVE_SMOOTH","SMOOTH","LAPLACIANSMOOTH") and
           not (m.type=="NODES" and m.node_group and m.node_group.get("hm_surface_action")) and
           (m.show_render or m.show_viewport) for m in obj.modifiers):
        raise ValueError("頂点対応を保証できないモディファイアがあります")
    r.obj["hm_fit_skin"]=name


def white_hands(r):
    if not r.obj.get("white_figure") or not r.obj.get("hm_bundled_actor") or r.obj.get("hm_fit_skin"):
        return []
    names={"07 · Hand."+s for s in "LR"}
    return [obj for obj in bpy.context.scene.objects if obj.type=="MESH" and
            (obj.name in names or obj.name.rsplit(".",1)[0] in names and obj.name.rsplit(".",1)[1].isdigit())
            and obj.find_armature()==r.obj
            and obj.data.users==1 and not (obj.library or obj.data.library)]


def studio_thighs(r):
    if not (r.obj.get("hm_bundled_actor") and r.obj.get("white_figure")
            and r.obj.get("hm_actor")=="female" and not r.obj.get("hm_fit_skin")):
        return ()
    pair=tuple(bpy.context.scene.objects.get("08 · Thigh."+s) for s in "LR")
    if not all(b and b.type=="MESH" and b.find_armature()==r.obj and not b.hide_render
               and not (b.library or b.data.library) and b.data.users==1 for b in pair):
        return ()
    return pair


def separate_thighs(r,action,pair,frame_range):
    """Distribute a small compression over each inward-facing thigh surface.

    Project both evaluated convex envelopes onto the rig's lateral axis.
    Each side absorbs half of the actual overlap. A smooth falloff bounds
    the derivative below one, so this map preserves the ordering of vertices.
    This is a local shape corrective, not a change to rest shape or joint limits.
    """
    scene=bpy.context.scene
    first,last=frame_range or (scene.frame_start,scene.frame_end)
    saved=scene.frame_current,scene.frame_subframe
    h=r.height
    axis=np.asarray(r.left,dtype=np.float64)
    extent=.016*h
    cap=.005*h
    rows=[{},{}]
    changed=[set(),set()]
    largest=0.
    entries=0
    try:
        for tick in range(2*first,2*last+1):
            f=tick/2
            scene.frame_set(tick//2,subframe=(tick%2)/2)
            graph=bpy.context.evaluated_depsgraph_get()
            inward=[]
            for j,ob in enumerate(pair):
                ev=ob.evaluated_get(graph)
                if ev.matrix_world!=r.obj.matrix_world or len(ev.data.vertices)!=len(ob.data.vertices):
                    return {"status":"topology_changed"}
                points=np.empty((len(ev.data.vertices),3),np.float32)
                ev.data.vertices.foreach_get("co",points.ravel())
                inward.append((1-2*j)*(points@axis))
            depth=min(cap,.5*max(0.,.0006*h-sum(x.min() for x in inward)))
            if depth<1e-7*h:continue
            largest=max(depth,largest)
            for j,x in enumerate(inward):
                u=np.maximum(0.,1-(x-x.min())/extent)
                mask=np.flatnonzero(u>0)
                gain=depth*u[mask]**2*(3-2*u[mask])
                rows[j][f]=(mask,((1-2*j)*gain[:,None]*axis).astype(np.float32))
                changed[j].update(mask)
                entries+=len(mask)
            if entries>2_000_000:return {"status":"corrective_table_budget"}
        if sum(len(t)*(len(ids)+1) for t,ids in zip(rows,changed))>2_000_000:
            return {"status":"corrective_table_budget"}
        for obj,table,ids in zip(pair,rows,changed):
            if table:offset_table(obj,action,table,np.array(sorted(ids),dtype=np.int32),.5)
        scale=(r.obj.matrix_world.to_3x3()@r.left).length*scene.unit_settings.scale_length
        return {"status":"applied" if largest else "already_clear","peak_m":round(float(largest)*scale,7),
                "ticks":len(rows[0]),"vertices":[len(ids)for ids in changed]}
    finally:
        scene.frame_set(saved[0],subframe=saved[1])


def stride_surface_ready(r,action,detail):
    """A saved contact corrective must be present in both viewport and render."""
    pair=studio_thighs(r)
    if not pair or not action or not isinstance(detail,dict):return False
    if detail.get("status")=="already_clear":return True
    if detail.get("status")!="applied":return False
    for obj in pair:
        mods=[m for m in obj.modifiers if m.type=="NODES" and m.node_group and
              m.node_group.get("hm_surface_action")==action]
        if len(mods)!=1 or not (mods[0].show_viewport and mods[0].show_render):return False
        group=mods[0].node_group
        tables=[n.inputs["Object"].default_value for n in group.nodes if n.bl_idname=="GeometryNodeObjectInfo"]
        attrs=[n.inputs["Name"].default_value for n in group.nodes if n.bl_idname=="GeometryNodeInputNamedAttribute"]
        if len(attrs)!=1 or attrs[0] not in obj.data.attributes:return False
        if len(tables)!=1 or not tables[0] or tables[0].type!="MESH":return False
        keys=tables[0].data.shape_keys
        if not (keys and len(keys.key_blocks)>1 and keys.animation_data and keys.animation_data.action):return False
    return True


def reference_modifiers(r):
    objects=set(white_hands(r))|set(studio_thighs(r))|{reference_skin(r)}
    return [m for obj in objects if obj for m in obj.modifiers if m.type=="NODES" and m.node_group and
            m.node_group.get("hm_surface_action") is not None]


def activate_surface(r,action):
    for modifier in reference_modifiers(r):
        enabled=modifier.node_group["hm_surface_action"]==action
        modifier.show_viewport=modifier.show_render=enabled


def project_edges(points,rest_edges,ends,rest_length,max_offset,iterations=18,origin=None):
    """Project local edge-length constraints while limiting each vertex displacement."""
    a,b=ends.T
    current=points.copy()
    if origin is None:origin=points
    for _ in range(iterations):
        lines=current[b]-current[a]
        length=np.linalg.norm(lines,axis=1)
        target=np.clip(length,.44*rest_length,2.30*rest_length)
        active=np.abs(target-length)>2e-6
        if not np.any(active): break
        av,bv=a[active],b[active]
        measured=length[active,None]
        direction=np.where(measured>1e-7,lines[active]/np.maximum(measured,1e-7),
                           rest_edges[active]/rest_length[active,None])
        step=.5*(measured-target[active,None])*direction
        delta=np.zeros_like(points)
        np.add.at(delta,av,step)
        np.add.at(delta,bv,-step)
        degree=np.bincount(np.r_[av,bv],minlength=len(current))
        current+=delta/np.maximum(degree,1)[:,None]
        offset=current-origin
        current=origin+offset*np.minimum(1,max_offset/np.maximum(1e-9,np.linalg.norm(offset,axis=1)))[:,None]
    return current-points


def shoe_sections(r,rest,shoe_mask=None):
    """Locate the sole, toe break and the hem above each shoe on the bundled knit outfit."""
    up=np.array(r.up)
    z=rest@up
    floor=z.min()
    side=(rest-np.array(r.point("hips")))@np.array(r.left)
    sections={}
    for label,sign in (("L",1),("R",-1)):
        ankle,ball=(np.array(r.point(k+"."+label)) for k in ("foot","toe"))
        forward=ball-ankle
        forward-=up*(forward@up)
        forward/=np.linalg.norm(forward)
        indices=np.flatnonzero((side*sign>0)&(z-floor<.18*r.height))
        along=(rest[indices]-ball)@forward
        bend=np.clip(abs(along)/(.028*r.height),0,1)
        hem=np.clip((floor+.18*r.height-z[indices])/(.085*r.height),0,1)
        sole=shoe_mask[indices] if shoe_mask is not None else z[indices]-floor<.087*r.height
        sections[label]=(indices,np.sign(along),bend*bend*(3-2*bend),hem*hem*(3-2*hem),sole)
    return sections,up,floor


def roll_shoes(r,points,geometry):
    """Roll a contacting shoe about its ball without displacing the ankle or collapsing its toe box."""
    sections,up,floor=geometry
    for side,(indices,sign,bend,hem,sole) in sections.items():
        shoe=points[indices]
        if min(shoe[sole]@up)>=floor: continue
        ankle,ball=(np.array(r.obj.pose.bones[r.names[k+"."+side]].head) for k in ("foot","toe"))
        forward=ball-ankle
        forward-=up*(forward@up)
        if np.linalg.norm(forward)<1e-6: forward=np.array(r.front)
        forward/=np.linalg.norm(forward)
        local=shoe-ball
        x,z=local@forward,local@up
        height=ball@up-floor
        angle=np.zeros(len(shoe))
        for direction in (-1,1):
            active=sole&(sign==direction)&(z+height<0)&(bend>.02)
            if not np.any(active): continue
            # Smallest rotation that brings each low sole point to the floor.
            rad=np.hypot(x[active],z[active])
            target=np.arcsin(np.clip(-height/np.maximum(rad,1e-8),-1,1))
            start=np.arctan2(z[active],x[active]*direction)
            turn=np.clip(np.max((target-start)/bend[active]),0,np.pi/2)
            angle+=direction*turn*bend*(sign==direction)*hem
        cos,sin=np.cos(angle),np.sin(angle)
        shoe+=((cos-1)*x-sin*z)[:,None]*forward+(sin*x+(cos-1)*z)[:,None]*up
        # A small residual at the hinge is carried by the entire shoe and fades into the trouser leg.
        lift=max(0,float(floor-min(shoe[sole]@up)))
        points[indices]=shoe+(lift*hem)[:,None]*up


def offset_table(obj,action,rows,indices,sample_step=1):
    # Store only vertices that actually move. Index zero represents an unchanged vertex.
    field=obj.data.attributes.new("hm_surface_row","INT","POINT")
    lookup=np.zeros(len(obj.data.vertices),dtype=np.int32)
    lookup[indices]=np.arange(1,len(indices)+1)
    field.data.foreach_set("value",lookup)
    mesh=bpy.data.meshes.new("Local corrective offsets")
    mesh.from_pydata([(0.,0.,0.)]*(len(indices)+1),[],[])
    table=bpy.data.objects.new("Surface offsets · "+action.name,mesh)
    bpy.context.scene.collection.objects.link(table)
    table.hide_render=True
    table.hide_select=True
    table.hide_set(True)
    table.shape_key_add(name="Basis")
    for frame,(affected,values) in rows.items():
        key=table.shape_key_add(name=f"Frame {frame}")
        offsets=np.zeros((len(indices)+1,3),np.float32)
        offsets[lookup[affected]]=values
        key.data.foreach_set("co",offsets.ravel())
        for f,v in ((frame-sample_step,0.),(frame,1.),(frame+sample_step,0.)):
            key.value=v
            key.keyframe_insert(data_path="value",frame=f)
    from animation import linearize
    linearize(mesh.shape_keys.animation_data.action)
    group=bpy.data.node_groups.new("Apply local surface offsets","GeometryNodeTree")
    group["hm_surface_action"]=action
    for io in ("INPUT","OUTPUT"): group.interface.new_socket(name="Geometry",in_out=io,socket_type="NodeSocketGeometry")
    nodes,connect=group.nodes,group.links.new
    source=nodes.new("NodeGroupInput")
    output=nodes.new("NodeGroupOutput")
    info=nodes.new("GeometryNodeObjectInfo")
    info.inputs["Object"].default_value=table
    index=nodes.new("GeometryNodeInputNamedAttribute")
    index.data_type="INT"
    index.inputs["Name"].default_value=field.name
    sample=nodes.new("GeometryNodeSampleIndex")
    sample.data_type="FLOAT_VECTOR"
    sample.domain="POINT"
    connect(info.outputs["Geometry"],sample.inputs["Geometry"])
    connect(nodes.new("GeometryNodeInputPosition").outputs["Position"],sample.inputs["Value"])
    connect(index.outputs["Attribute"],sample.inputs["Index"])
    change=nodes.new("GeometryNodeSetPosition")
    connect(source.outputs["Geometry"],change.inputs["Geometry"])
    connect(sample.outputs["Value"],change.inputs["Offset"])
    connect(change.outputs["Geometry"],output.inputs["Geometry"])
    mod=obj.modifiers.new("Surface correction · "+(obj.name+" · " if obj.name.startswith("07 · Hand.") else "")+action.name,"NODES")
    mod.node_group=group
    return mod


def correct_reference_surface(r,action,frame_range=None,frames=None,floor_z=None):
    obj=reference_skin(r)
    for m in reference_modifiers(r):
        m.show_viewport=m.show_render=False
    hands=white_hands(r)
    result=None
    if obj is not None and obj not in hands:
        result=_correct_mesh(r,obj,action,frame_range,frames,floor_z)
    # The white figures have two independent hand skins. Neither is reliably
    # the largest mesh. Keep their corrections bound to the generated Action.
    if hands and (not frames or any(f.get("motion") in ("hold","point","cross","think","angry","pick","laugh",
                                      "fidget","pinch","fist") or f.get("sole_roll") for f in frames.values())):
        details={hand.name:_correct_mesh(r,hand,action,frame_range,frames,floor_z,True) for hand in hands}
        # The elbow-only repair guard consumes a top-level status. Propagate
        # a failed projection from either hand even when the body was clear.
        states=[row["status"] for row in details.values()]
        if result:
            states.append(result["status"])
        status=next((state for state in states if state not in ("applied","already_clear")),
                    "applied" if "applied" in states else "already_clear")
        result={**(result or {}),"status":status,"hands":details}
    if frames and all(t.get("motion")=="run" and t.get("studio_stride") for t in frames.values()):
        pair=studio_thighs(r)
        if not pair:return {**(result or {}),"status":"thigh_surface_unavailable"}
        if pair:
            leg=separate_thighs(r,action,pair,frame_range)
            status=(result or {}).get("status","already_clear")
            if status=="already_clear" or leg["status"] not in ("applied","already_clear"):status=leg["status"]
            result={**(result or {}),"thighs":leg,"status":status}
    return result


class KnuckleSkin:
    """Fair the skin through folds while carrying detail in each bone's frame.

    A rigid motion commutes with the neighborhood average, so its rest details
    cancel exactly. Only a change across the joint can change the silhouette.
    """
    def __init__(self,r,obj,rest,edges,scale,precision):
        self.limit=.0044*r.height*scale
        self.taper=.000008*r.height*scale
        self.a,self.b=np.vstack((edges,edges[:,::-1])).T
        self.degree=np.maximum(1,np.bincount(self.a,minlength=len(rest)))[:,None]
        self.steps=7 if r.obj.get("hm_actor")=="female" else (16 if precision else 11)
        detail=rest-self.average(rest)
        groups={g.index:r.obj.pose.bones.get(g.name) for g in obj.vertex_groups}
        groups={k:b for k,b in groups.items() if b and b.bone.use_deform}
        self.terms=[]
        weights={}
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group in groups and g.weight>0:
                    if g.group not in weights:weights[g.group]=np.zeros(len(rest))
                    weights[g.group][v.index]=g.weight
        total=sum(weights.values())
        for k,w in weights.items():
            b=groups[k]
            ids=np.flatnonzero(w)
            local=b.bone.matrix_local.to_quaternion().inverted().to_matrix()
            term=detail[ids]*(w[ids]/total[ids])[:,None]
            self.terms.append((b,ids,term@np.asarray(local).T))

    def average(self,x):
        for _ in range(self.steps):
            mean=np.stack([np.bincount(self.a,x[self.b,k],minlength=len(x)) for k in range(3)],axis=1)/self.degree
            x=.05*x+.95*mean
        return x

    def apply(self,points,amount):
        delta=self.average(points)-points
        for b,ids,term in self.terms:
            delta[ids]+=term@np.asarray(b.matrix.to_quaternion().to_matrix()).T
        length=np.maximum(1e-10,np.linalg.norm(delta,axis=1))
        gain=np.minimum(1.,self.limit/length)*np.clip(length/self.taper-1.,0.,1.)
        points+=delta*gain[:,None]*amount


def _correct_mesh(r,obj,action,frame_range,frames,floor_z,hand=False):
    mesh=obj.data
    rest=np.empty((len(mesh.vertices),3),np.float32)
    mesh.vertices.foreach_get("co",rest.ravel())
    shoes=None
    if obj.get("hm_reference_skin"):
        if frames is None:
            from animation import action_meta
            frames=action_meta(r).get("frames",{})
        if any(frame.get("motion") in ("walk","run") for frame in frames.values()):
            mask=None
            field=mesh.attributes.get("hm_shoe_surface")
            if field and field.data_type=="BOOLEAN" and field.domain=="POINT":
                mask=np.empty(len(rest),dtype=bool)
                field.data.foreach_get("value",mask)
            shoes=shoe_sections(r,rest,mask)
            if floor_z is not None:
                # Custom inspection floors use world Z. Only a level actor can use a planar sole correction.
                world=np.array(obj.matrix_world)
                up=shoes[1]
                vertical=world[:3,:3]@up
                if vertical[2]<=0 or np.linalg.norm(vertical[:2])>1e-5: shoes=None
                else: shoes=(shoes[0],up,(floor_z-world[2,3])/vertical[2])
    edges=np.empty((len(mesh.edges),2),np.int32)
    mesh.edges.foreach_get("vertices",edges.ravel())
    lines=rest[edges[:,1]]-rest[edges[:,0]]
    lengths=np.linalg.norm(lines,axis=1)
    valid=lengths>1e-5
    edges,lines,lengths=edges[valid],lines[valid],lengths[valid]
    if not len(edges): return None
    scene=bpy.context.scene
    saved=scene.frame_current,scene.frame_subframe
    before=1.
    rows={}
    max_offset=0.
    affected=set()
    shoe_frames=set()
    scale=(r.obj.matrix_world.to_3x3()@r.up).length / max(abs(s) for s in obj.matrix_world.to_scale())
    limit=(.0048 if hand else .010 if r.obj.get("hm_sample") else .014)*r.height*scale
    fold=None
    if hand and frames:
        side=obj.name.split(".")[1]
        if any(f.get("knuckle",{}).get(side) for f in frames.values()):
            fold=KnuckleSkin(r,obj,rest,edges,scale,any(f.get("motion")=="pinch" for f in frames.values()))
    seated_limit=limit
    if not hand and r.obj.get("hm_scan_source"):
        # When rising from deep hip flexion, the photographed seat of the jeans
        # needs more fabric travel than the cuffs. Limit the extra movement to
        # the central upper thighs, tapering towards the waistband and knees.
        relative=(rest-np.array(r.point("hips")))/r.height
        side=abs(relative@np.array(r.left))
        down=-(relative@np.array(r.up))
        seat=np.clip((.105-side)/.057,0,1)*np.clip((down-.035)/.045,0,1)*np.clip((.205-down)/.057,0,1)
        seated_limit=limit+.018*r.height*seat
    try:
        first,last = frame_range or (scene.frame_start,scene.frame_end)
        # A planted toe follows a curved path between bone keys. Sample that
        # interval too, so slow playback retains the shape of the contacting shoe.
        ticks=2
        # A 60 fps hand already gets denser corrections per second than
        # half-frame sampling at 24 fps. Keep long tables within the same cap.
        if (fold and scene.render.fps/scene.render.fps_base>=48
                and (2*(last-first)+1)*len(rest)>2_000_000):
            ticks=1
        for tick in range(first*ticks,last*ticks+1):
            whole,part=divmod(tick,ticks)
            frame=tick/ticks
            scene.frame_set(whole,subframe=part/ticks)
            posed=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            if len(posed.vertices)!=len(rest): return {"status":"topology_changed"}
            points=np.empty_like(rest)
            posed.vertices.foreach_get("co",points.ravel())
            original=points.copy()
            if fold:
                a=frames.get(str(whole),{}).get("knuckle",{}).get(side,0.)
                b=frames.get(str(whole+1),{}).get("knuckle",{}).get(side,0.)
                amount=a+(b-a)*part/ticks
                if amount:fold.apply(points,amount)
            if shoes and frames.get(str(whole),{}).get("motion")=="walk":
                roll_shoes(r,points,shoes)
                if np.linalg.norm(points-original,axis=1).max()>.012*r.height:
                    points[:]=original
                elif np.any(abs(points-original)>2e-6):shoe_frames.add(whole)
            length=np.linalg.norm(points[edges[:,1]]-points[edges[:,0]],axis=1)
            ratio=length/lengths
            before=max(before,float(np.max(np.maximum(ratio,1/np.maximum(ratio,1e-6)))))
            offsets=points-original
            if np.min(ratio)<.44 or np.max(ratio)>2.30:
                seated=frames and frames.get(str(whole),{}).get("motion") in ("sit","rise")
                offsets+=project_edges(points,lines,edges,lengths,seated_limit if seated else limit,
                                       iterations=54 if (seated and r.obj.get("hm_scan_source")) or fold else 18,
                                       origin=original if fold else None)
            if fold:
                offsets*=np.minimum(1.,limit/np.maximum(1e-9,np.linalg.norm(offsets,axis=1)))[:,None]
            norms=np.linalg.norm(offsets,axis=1)
            selected=np.flatnonzero(norms>2e-6)
            if not len(selected): continue
            max_offset=max(max_offset,float(norms.max()))
            affected.update(map(int,selected))
            rows[frame]=(selected,offsets[selected])
            if len(affected)*len(rows)>2_000_000:
                return {"status":"corrective_table_budget","raw_peak":before}
        if not rows or (before<=3.00001 and not shoe_frames and not fold): return {"status":"already_clear","raw_peak":round(before,6)}
        indices=np.array(sorted(affected),dtype=np.int32)
        offset_table(obj,action,rows,indices,1/ticks)
        return {"status":"applied","raw_peak":round(before,6),"affected_vertices":len(indices),
                "frames_with_offsets":len({int(f) for f in rows}),"shoe_roll_frames":len(shoe_frames),
                "samples_with_offsets":len(rows),"sample_interval_frames":1/ticks,
                "max_vertex_offset_m":round(max_offset*max(abs(s) for s in obj.matrix_world.to_scale())*bpy.context.scene.unit_settings.scale_length,6)}
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
