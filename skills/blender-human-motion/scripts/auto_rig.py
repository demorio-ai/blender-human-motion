"""Build a separate FK rig for one unskinned mesh. Runs in the output session only."""
import bpy
import numpy as np
from contact import coords,transform
from rig import Rig
from landmarks import landmarks


def diffuse(ob,e,origin,bones,passes=6):
    # Normalize Blender's heat field and diffuse along the surface (not across
    # physically close fingers/armpits). Keep digit detail after two passes.
    n=len(ob.data.vertices)
    g=list(ob.vertex_groups)
    w=np.zeros((n,len(g)),np.float64)
    for v in ob.data.vertices:
        for m in v.groups:w[v.index,m.group]=m.weight
    w/=w.sum(1,keepdims=True)
    x,y=e.T
    a,b=np.concatenate([x,y]),np.concatenate([y,x])
    deg=np.maximum(1,np.bincount(a,minlength=n))
    small=[i for i,v in enumerate(g) if v.name.startswith(("thumb","middle","index","ring","pinky","hand","foot","ball"))]
    locked=w[:,small].sum(axis=1)>.14
    scope=np.ones(n,dtype=bool)
    for j in range(passes):
        if j==2:scope=~locked
        for i in range(w.shape[1]):
            mean=np.bincount(a,weights=w[b,i],minlength=n)/deg
            w[scope,i]=.25*w[scope,i]+.75*mean[scope]
    # A very short edge in the armpit or jaw can span a whole graph
    # diffusion step. Regularize in metric space around mobile joints.
    p=transform(ob.matrix_world,coords(ob.data))-origin
    height=np.ptp(p[:,2])
    names={v.name:v.index for v in g}
    def ramp(t):
        t=np.clip(t,0,1)
        return t*t*(3.-2.*t)
    head=bones["Head"][0]
    mask=ramp((p[:,2]-head[2])/height/.069+.40)*ramp((.117-np.abs(p[:,0])/height)/.04)
    face=ramp((head[1]-p[:,1])/height/.037)*ramp((p[:,2]-head[2])/height/.043+.94)
    mask=np.maximum(mask,face)
    w*=1-mask[:,None]
    w[:,names['Head']]+=mask
    for side,sign in (('L',1),('R',-1)):
        knee=bones["shin."+side][0]
        keys=[names[k+"."+side] for k in ("thigh","shin")]
        blend=ramp((p[:,2]-knee[2])/height/.18+.5)
        value=w[:,keys].sum(1)
        w[:,keys[0]]=value*blend
        w[:,keys[1]]=value*(1.-blend)
        pivot=bones["upper_arm."+side][0]
        q=(p-pivot)/height
        # Smooth only the shoulder seam. Forearm, hand and head remain independent.
        free=np.array([names[n] for n in ('spine_01','chest','upper_arm.'+side,'clavicle.'+side,'neck')])
        mass=w[:,free].sum(1)
        ids=np.flatnonzero((mass>.01)&(p[:,0]*sign>-.02*height))
        raw=w[ids][:,free]
        influence=ramp((.133-np.linalg.norm(q[ids],axis=1))/.055)
        for i in ids[influence>0]:
            d=q[ids]-q[i]
            kernel=np.maximum(0,1.-np.einsum('ij,ij->i',d,d)/.087**2)**3
            candidate=kernel @ raw
            if candidate.sum()>0:
                t=ramp((.133-np.linalg.norm(q[i]))/.055)
                w[i,free]=w[i,free]*(1-t)+t*mass[i]*candidate/candidate.sum()
        # Transfer load into the collar across a physical band rather than
        # cutting all armpits at the same weight. Normalize by measured span.
        local=q[:,0]*sign
        along=local*.91-q[:,2]*.36-q[:,1]*.16
        near=ramp((.218-np.linalg.norm(q,axis=1))/.135)*ramp((p[:,0]*sign/height-.010)/.047)
        broad=ramp((abs(pivot[0])/height-.070)/.019)
        free=[names[n] for n in ('spine_01','chest','upper_arm.'+side,'clavicle.'+side)]
        load=w[:,free].sum(1)*near
        delta=ramp((along-(.044-.062*broad))/.269+.5)
        field=np.array([0.*delta,(1-delta)*.22,delta,(1.-delta)*.78]).T
        w[:,free]=w[:,free]*(1.-near[:,None])+load[:,None]*field
        sole=ramp((.051-p[:,2]/height)/.024)*(p[:,0]*sign>0)
        feet=[names[k+"."+side] for k in ("foot","ball")]
        w*=1.-sole[:,None]
        w[:,feet[0]]+=sole*(1.-ramp((bones['ball.'+side][0][1]-p[:,1])/height/.035+.45))
        w[:,feet[1]]+=sole*ramp((bones['ball.'+side][0][1]-p[:,1])/height/.035+.45)
    w[w<.00001]=0
    w/=w.sum(1,keepdims=True)
    ids=list(range(n))
    for i,group in enumerate(g):
        group.remove(ids)
        for j in np.flatnonzero(w[:,i]):
            group.add([int(j)],float(w[j,i]),'REPLACE')


# Parameters for new heat-weighted copies only. Each candidate starts from
# the same bind. Never infer a preset from a file name, sex or motion label.
SHOULDERS = {
    # Optional shoulder field (position, width, vertical tilt, depth tilt),
    # midline protection, spatial smoothing and number of iterations.
    "contour": (None, (.32,1.13,.24,.64), (.26,1.25,.55,1.30,1.), 42),
    "narrow": ((-.077,.142,1.14,-.08), (.68,1.08,.66,0.), (.26,1.60,.5,1.30,1.), 14),
    "slope": ((-.041,.193,.92,-.22), (.57,1.02,.36,.24), (.26,1.16,.4,1.30,1.), 34),
    "support": ((-.079,.213,.82,-.27), (.47,.91,.37,.26), (.34,2.08,.26,1.63,.44), 46),
    "support_soft": ((-.062,.220,1.03,-.26), (.47,.86,.32,.26), (.34,2.08,.26,1.63,.44), 48),
    "support_short": ((-.084,.201,.74,-.28), (.47,.91,.39,.26), (.34,2.08,.37,1.63,.44), 38),
    "spread": ((-.081,.239,.67,-.34), (.47,.96,.37,.37), (.34,2.24,.23,1.55,.44), 48),
}


def read_weights(ob):
    w = np.zeros((len(ob.data.vertices),len(ob.vertex_groups)))
    for v in ob.data.vertices:
        for g in v.groups:
            w[v.index,g.group] = g.weight
    return w


def write_weights(ob, w):
    skin=[g.index for g in ob.vertex_groups if g.name!="Motion surface influence"]
    if not np.isfinite(w).all() or w.min() < 0 or np.max(abs(w[:,skin].sum(1)-1.)) > 1.e-4:
        raise ValueError("変形ウェイトの正規化を確認してください")
    previous = read_weights(ob)
    for i in np.flatnonzero(np.any(w!=previous,axis=0)):
        group = ob.vertex_groups[int(i)]
        ids = np.flatnonzero(w[:,i]!=previous[:,i])
        group.remove(ids.tolist())
        for j in ids[w[ids,i]>0]:
            group.add([int(j)],float(w[j,i]),'REPLACE')
    ob.data.update()
    bpy.context.view_layer.update()


def guard_torso(r, ob, original, profile):
    """Return local skin weights and a separate influence mask for corrective smoothing."""
    field,center,falloff,it = SHOULDERS[profile]
    w = original.copy()
    p = transform(r.obj.matrix_world.inverted()@ob.matrix_world,coords(ob.data))
    height = np.ptp(p[:,2])
    chest = np.array(r.point("chest"))
    h = r.point("neck").z-chest[2]
    width = abs(r.point("upper_arm.L").x)
    if min(height,h,width)<1.e-6:
        raise ValueError("肩と胸の位置を確認してください")
    x,_,z = (p-chest).T
    z /= h
    x /= width

    def ease(t):
        t = np.clip(t,0.,1.)
        return t*t*(3.-2.*t)

    def group(role):
        return ob.vertex_groups[r.names[role]].index

    inner,outer,share,top = center
    band = ease((outer-abs(x))/(outer-inner))*ease((z+1.05)/.74)*(1.-ease((z-top)/.80))
    blend = ease((z+.45)/.72)
    trunk,spine = group("chest"),group("spine")
    for side,sign in ((".L",1.),(".R",-1.)):
        u,c = group("upper_arm"+side),group("clavicle"+side)
        pivot = np.array(r.point("upper_arm"+side))
        q = (p-pivot)/height
        if field:
            # Keep the distal arm free. Only redistribute existing weight
            # within the four bones sharing the shoulder seam.
            shift,span,tilt,back = field
            amount = ease((.205-np.linalg.norm(q,axis=1))/.107)*ease((p[:,0]*sign/height-.009)/.038)
            along = q[:,0]*sign-tilt*q[:,2]-back*q[:,1]
            keep = .75*ease((1.20-abs(x))/.88)*ease((z+.83)/.79)
            arm = ease((along-shift)/span+.5)*(1.-keep)
            breast = (1.-arm)*(.1+.24*keep)
            ids = [spine,trunk,u,c]
            skin = np.stack([np.zeros_like(arm),breast,arm,1.-arm-breast],axis=1)
            w[:,ids] += amount[:,None]*(skin*w[:,ids].sum(1)[:,None]-w[:,ids])
            protected = band
        else:
            protected = ease((outer-abs(x))/(outer-inner))*ease((z+1.4)/.85)*(1.-ease((z-top)/.75))
        transfer = w[:,u]*protected
        w[:,u] -= transfer
        w[:,c] += transfer
        collar = w[:,c]*protected*share
        w[:,c] -= collar
        if field:
            w[:,trunk] += collar
        else:
            w[:,trunk] += collar*blend
            w[:,spine] += collar*(1.-blend)
            shaft = np.array(r.point("forearm"+side))-pivot
            length = np.linalg.norm(shaft)
            if length<1.e-6:raise ValueError("上腕の長さが不足しています")
            local = (p-pivot)/length
            along = local@(shaft/length)
            distance = np.linalg.norm(local-along[:,None]*shaft/length,axis=1)
            mask = ease((along+.10)/.48)*ease((p[:,0]*sign-width*.76)/.075)*ease((.5-distance)/.23)
            transfer = w[:,c]*mask
            w[:,c] -= transfer
            w[:,u] += transfer
        # Fade the collar influence along the humerus, so the shoulder
        # keeps clearance from the head without bending the distal arm.
        relief = {"contour":(.588,1.251,1.249,-.655),"narrow":(.311,1.034,1.161,-.045),
                  "support":(.202,.739,.931,-.033),"spread":(.16,1.12,1.47,.08)}
        response = "support" if profile.startswith("support_") else profile
        if response in relief:
            strength,end,span,tilt = relief[response]
            shaft = np.array(r.point("forearm"+side))-pivot
            length = np.linalg.norm(shaft)
            if length<1.e-6:raise ValueError("上腕の長さが不足しています")
            local = (p-pivot)/length
            along = local@(shaft/length)
            taper = strength*ease((end-along-tilt*local[:,2])/span)*ease((sign*p[:,0]/height-.022)/.043)
            transfer = w[:,u]*taper
            w[:,u] -= transfer
            w[:,c] += transfer
        if not field:
            # Restore part of the inner axillary fold. The outer arm must
            # remain independent of this transition when lowering the arm.
            distance = np.linalg.norm(local-[-.221*sign,0.,-.40],axis=1)
            lateral = ease((p[:,0]*sign/abs(pivot[0])-.30)/.40)
            shift = w[:,c]*ease((.564-distance)/.31)*.524*lateral
            w[:,c] -= shift
            w[:,u] += shift
        if falloff[-1]<1.:
            # Keep the existing flexion crease when the shoulder treatment
            # also changes smoothing at the elbow.
            elbow = np.array(r.point("forearm"+side))
            axis = np.array(r.point("hand"+side))-pivot
            local = (p-elbow)/height
            seam = ease((.058-np.linalg.norm(local,axis=1))/.03)*.21
            pair = [u,group("forearm"+side)]
            mix = ease(.5+local@(axis/np.linalg.norm(axis))/.145)
            weights = np.stack((1.-mix,mix),axis=1)
            w[:,pair] += seam[:,None]*(w[:,pair].sum(1)[:,None]*weights-w[:,pair])
    low,high,center_scale,to_neck,legs = falloff
    zone = ease((high-abs(x))/(high-low))*ease((z+.95)/.62)*ease((to_neck-z)/(.64 if legs<1 else .7))
    smoothing = (1.-(1.-center_scale)*zone)*(legs+(1.-legs)*ease((z+2.14)/1.2))
    # Fading torso smoothing over the hips must not also reduce the mask
    # under the sole. Restore its full influence gradually below the calf.
    if legs<1.:
        above_floor = (p[:,2]-p[:,2].min())/height
        smoothing += (1.-smoothing)*ease((.195-above_floor)/.115)
    return np.maximum(0.,w).astype(np.float32).astype(float),smoothing,it


def apply_profile(r,mesh,original,profile,iterations):
    """Only the newly generated mesh can receive this non-deforming mask."""
    smooth=mesh.modifiers[-1]
    mask="Motion surface influence"
    if smooth.type!="CORRECTIVE_SMOOTH" or smooth.vertex_group not in ("",mask):
        raise ValueError("自動リグの平滑化を確認してください")
    old=mesh.vertex_groups.get(mask)
    if old:
        smooth.vertex_group=""
        mesh.vertex_groups.remove(old)
    if profile=="original":
        smooth.iterations=iterations
        write_weights(mesh,original)
        return
    w,influence,smooth.iterations=guard_torso(r,mesh,original,profile)
    write_weights(mesh,w)
    g=mesh.vertex_groups.new(name=mask)
    for i,value in enumerate(influence):
        g.add([i],float(value),'REPLACE')
    smooth.vertex_group=g.name
    mesh.data.update()
    bpy.context.view_layer.update()


def leg_weights(r,mesh,original,knee_band,pelvis_strength):
    """Distribute bending behind the knee and limit contralateral thigh pull."""
    w=original.copy()
    p=transform(r.obj.matrix_world.inverted()@mesh.matrix_world,coords(mesh.data))
    height=np.ptp(p[:,2])
    def group(role):return mesh.vertex_groups[r.names[role]].index
    def ease(t):
        t=np.clip(t,0.,1.)
        return t*t*(3.-2.*t)
    q=(p-np.array(r.point("hips")))/height
    center=ease((.062-abs(q[:,0]))/.056)*ease((q[:,2]+.137)/.083)*ease((.04-q[:,2])/.05)
    for s in (".L",".R"):
        thigh,shin=group("thigh"+s),group("shin"+s)
        if pelvis_strength:
            move=w[:,thigh]*pelvis_strength*center
            w[:,thigh]-=move
            w[:,group("hips")]+=move
        if knee_band:
            local=(p-np.array(r.point("shin"+s)))/height
            mass=w[:,thigh]+w[:,shin]
            weight=ease((local[:,1]+.021)/.046)*ease((.144-abs(local[:,2]))/.056)
            flex=ease(.5+local[:,2]/knee_band)
            w[:,thigh]+=weight*(mass*flex-w[:,thigh])
            w[:,shin]=mass-w[:,thigh]
    return np.maximum(w,0.).astype(np.float32).astype(float)


def build(mesh_name=None):
    scene=bpy.context.scene
    if any(o.type=="ARMATURE" for o in scene.objects):
        raise ValueError("既に骨格があります。既存の骨格で体格に合わせてください")
    choices=[o for o in scene.objects if o.type=="MESH" and (not mesh_name or o.name==mesh_name)]
    if len(choices)!=1:
        raise ValueError("全身の単一メッシュを --mesh で指定してください")
    ob=choices[0]
    if (not ob.visible_get() or ob.hide_render or ob.library or ob.parent or ob.constraints or ob.data.shape_keys
            or ob.vertex_groups or ob.matrix_world.determinant()<=0 or ob.data.users>1
            or ob.animation_data and (ob.animation_data.action or ob.animation_data.nla_tracks)
            or any(m.type!="MULTIRES" for m in ob.modifiers)):
        raise ValueError("単独の未加工メッシュが必要です。親、制約、共有、頂点グループ、モディファイアを確認してください")
    removed=[]
    if ob.animation_data:
        for d in list(ob.animation_data.drivers):
            # Some exported base meshes retain visibility drivers targeting
            # deleted masks. Remove only unresolvable visibility paths, on this copy.
            if d.data_path.startswith('modifiers["') and d.data_path.endswith('"].show_viewport'):
                try:ob.path_resolve(d.data_path)
                except ValueError:
                    removed.append(d.data_path)
                    ob.animation_data.drivers.remove(d)
                    continue
            raise ValueError("オブジェクトのドライバーを確認してください")
    for m in ob.modifiers:
        m.levels=0
        m.render_levels=0
    bpy.context.view_layer.update()
    vertices=transform(ob.matrix_world,coords(ob.data))
    e=np.empty(len(ob.data.edges)*2,dtype=np.int32)
    ob.data.edges.foreach_get('vertices',e)
    origin,bones=landmarks(vertices,e.reshape(-1,2))
    arm=bpy.data.armatures.new("Motion FK")
    rig=bpy.data.objects.new("Motion FK",arm)
    scene.collection.objects.link(rig)
    rig.location=origin
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for n,(a,b,_) in bones.items():
            eb=arm.edit_bones.new(n)
            eb.head=a
            eb.tail=b
        for n,(_,_,parent) in bones.items():
            if parent:arm.edit_bones[n].parent=arm.edit_bones[parent]
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    ob.select_set(True)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO',keep_transform=True)
    bpy.context.view_layer.update()
    if ob.find_armature()!=rig or any(not v.groups or sum(g.weight for g in v.groups)<1.e-6 for v in ob.data.vertices):
        raise ValueError("ウェイト計算に失敗しました。穴・重複や離れた部品を確認してください")
    diffuse(ob,e.reshape(-1,2),origin,bones)
    if any(abs(sum(m.weight for m in v.groups)-1.)>1.e-4 for v in ob.data.vertices):
        raise ValueError("頂点ウェイトの正規化を確認してください")
    mod=next(m for m in ob.modifiers if m.type=="ARMATURE")
    mod.use_deform_preserve_volume=True
    smooth=ob.modifiers.new("Motion volume","CORRECTIVE_SMOOTH")
    smooth.smooth_type='LENGTH_WEIGHTED'
    smooth.factor=.65
    smooth.iterations=50
    r=Rig(rig)
    r.require(r.lookup)
    rig["hm_auto_rig"]=1
    if removed:rig["hm_stale_visibility_paths"]="\n".join(removed)
    rig["hm_primary"]=True
    return r
