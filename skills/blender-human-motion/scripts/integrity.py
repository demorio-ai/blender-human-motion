"""Coverage and contact tests independent of the pose solver. Measurements are in world units."""
import math
import numpy as np
from mathutils import Vector
from contact import transform,coords,count_pairs,inside_patch,support_patch

RULES={
 "lap_palm_gap":("掌の表面が指定した腿に届かない","肘の高さと前腕の向きを調整し、手首を折らずに掌を腿へ沿わせる"),
 "lap_finger_gap":("親指以外で腿に近い指が2本に満たない","掌の向きと4指の開きを確認し、小指だけで支えない姿勢にする"),
 "leg_floor":("膝または脚の表面が床下に入った","膝をつく前後の骨盤と足の置き場所を合わせる"),
 "bearing":("支持する手の長軸が指定方向と違う","手首から中指の付け根までの向きを確認する"),
 "pad_gap":("指定した部分が面に近づいていない","目的に応じて掌・指・親指を別に面へ合わせる"),
 "pad_depth":("支持する手が面の中に入った","指と掌の深さを独立に合わせる"),
 "box_support":("手を離した箱を支える台がない","置く前後に箱底の中央と四隅が台に乗るか確認する"),
 "box_skin_drift":("箱に近い同一の皮膚頂点が保持開始位置からずれた","箱の座標系で掌・親指・各指の滑りと手首のウェイトを確認する"),
 "box_patch":("掌が点でしか近づいていない","掌の向きと親指の開きを調整する"),
 "lower_surface":("胴・手・脚の間で変形後の面が交差","膝の向き、股関節と肩の位置を調整する"),
 "limb_prop":("手以外の部位が指定物を横切った","接近と離脱を含めて通過点を調整する"),
 "hand_floor":("手が床を貫通","手の高さと向きを修正する"),
 "weight_transfer":("片脚支持が続く間に推定重心が支持足から大きく離れた","踏み替え前の骨盤移動と接地順序を目視確認する"),
}

def lap_gap(audit,f,cues,parts,clouds,metres,required,missing):
    """Distance to a posed thigh, independently for palm and four fingers.

    An isolated near thumb or little finger cannot certify a resting hand.
    This measures vertex-to-surface proximity, not grip pressure.
    """
    for side,cue in cues.items():
        hand="hand."+side
        thigh="thigh."+cue["leg"]
        required["lap_palm_gap"]+=1
        required["lap_finger_gap"]+=1
        regions=clouds.get(hand,{})
        surfaces=parts.get(thigh,[])
        if not surfaces:
            missing.add("腿の面を同定できません "+thigh)
            continue
        gaps={}
        for region in ("palm","index","middle","ring","pinky"):
            if not regions.get(region):
                missing.add("腿に置く手の測定点が不足 "+region+"."+side)
                continue
            points=np.concatenate(regions[region])
            best=math.inf
            for patch in surfaces:
                # A lower bound to the mesh from each vertex. Find a small
                # search radius first and discard only provably farther points.
                rect=np.maximum(0.,np.maximum(patch.lo-points,points-patch.hi))
                bound=np.einsum("ij,ij->i",rect,rect)
                tree=patch.bvh()
                for i in np.argsort(bound):
                    if bound[i]>(best+1e-6)**2:break
                    hit=tree.find_nearest(tuple(points[i]))[3]
                    if hit is not None:best=min(best,hit)
            if not math.isfinite(best):
                missing.add("腿までの距離を測れません "+region+"."+side)
                continue
            gaps[region]=best*metres*1000.
        if "palm" in gaps:
            audit.record("lap_palm_gap",f,hand,gaps["palm"],cue["mm"],"mm",component=thigh)
        fingers={k:v for k,v in gaps.items() if k!="palm"}
        if len(fingers)==4:
            audit.record("lap_finger_gap",f,hand,sorted(fingers.values())[1],cue["mm"],"mm",
                         component=thigh,gaps_mm={k:round(v,4) for k,v in fingers.items()})


def key_owners(objects):
    """Visit only linked controls. A parent, target or driver can animate an unkeyed bone."""
    pending=list(objects)
    visited=set()
    while pending:
        item=pending.pop()
        if item is None:continue
        key=item.as_pointer()
        if key in visited:continue
        visited.add(key)
        yield item
        data=getattr(item,"data",None)
        if data is not None and hasattr(data,"animation_data"):
            pending.extend((data,getattr(data,"shape_keys",None)))
        pending.append(getattr(item,"parent",None))
        pose=getattr(item,"pose",None)
        for owner in (item,*(pose.bones if pose else ())):
            for c in getattr(owner,"constraints",()):
                for attr in ("target","pole_target","space_object","camera","depth_object"):
                    pending.append(getattr(c,attr,None))
                for link in getattr(c,"targets",()):
                    pending.append(getattr(link,"target",None))
        for mod in getattr(item,"modifiers",()):
            if mod.type in ("ARMATURE","HOOK","LATTICE","MESH_DEFORM","SURFACE_DEFORM"):
                pending.append(getattr(mod,"object",None) or getattr(mod,"target",None))
        anim=getattr(item,"animation_data",None)
        if anim:
            for curve in anim.drivers:
                for var in curve.driver.variables:
                    pending.extend(t.id for t in var.targets if t.id is not None)


def rotation_samples(curve,first,last,div,times):
    """Unwrapped Euler/axis-angle channels can turn fully between two identical poses."""
    path=curve.data_path.rsplit(".",1)[-1]
    quaternion=path=="rotation_quaternion"
    if not quaternion and path!="rotation_euler" and not (path=="rotation_axis_angle" and curve.array_index==0):
        return
    if curve.mute:return
    keys=curve.keyframe_points
    for i in range(1,len(keys)):
        a,b=keys[i-1],keys[i]
        x,y=a.co
        end,z=b.co
        if x>=last or end<=first or end<=x or a.interpolation=="CONSTANT":continue
        travel=abs(z-y)
        if a.interpolation=="BEZIER":
            u,v=a.handle_right.y,b.handle_left.y
            travel=abs(y-u)+abs(u-v)+abs(v-z)
        if not math.isfinite(travel):raise ValueError("回転キーの値が有限ではありません")
        # Refine only high-travel intervals. Values are an invitation to sample,
        # never evidence of an error: the verdict comes from evaluated bones.
        overshoot=a.interpolation=="BEZIER" and travel>abs(z-y)+1e-5
        if quaternion:
            # Quaternion components are dimensionless, not angles. A handle
            # excursion can hide a complete out-and-back between equal keys.
            # Use it to request observations, never to classify a rotation.
            if not overshoot or travel<.08 or (end-x)*div>=4:continue
            n=4
        else:
            n=math.ceil(travel/(math.pi/2)-1e-6)
            if overshoot:n=max(4,n)
        if n<=1 or (a.interpolation=="LINEAR" and n<=(end-x)*div):continue
        if n>400000:raise ValueError("回転キーの変化が大きすぎます。回転区間を分割してください")
        for j in range(1,n):
            t=x+(end-x)*j/n
            if first<t<last and abs(t*div-round(t*div))>1e-5:
                times.add(t)
                if len(times)>400001:raise ValueError("検査区間を分割してください")


def timeline(first,last,base,fps,rate,objects):
    # Always include actual keyed instants, even on the prop's transform or
    # mesh keys. Regular samples cannot prove collision-free swept motion.
    from animation import curves
    if type(rate) not in (int,float) or not 0<=rate<=240:raise ValueError("sample_hz は0〜240です")
    div=max(base,math.ceil(rate/fps))
    if div>1 and base==2 and div%2:div+=1
    if (last-first)*div>400000:raise ValueError("検査区間を分割してください")
    times={i/div for i in range(first*div,last*div+1)}
    for owner in key_owners(objects):
        anim=getattr(owner,"animation_data",None)
        if not anim or not anim.action:continue
        for c in curves(anim.action,anim.action_slot):
            k=c.keyframe_points
            if not k:continue
            rotation_samples(c,first,last,div,times)
            a=np.empty(len(k)*2,dtype=np.float32)
            k.foreach_get("co",a)
            for x in np.unique(a[::2]):
                v=float(x)
                if not first<=v<=last or abs(round(v*div)/div-v)<1e-5:continue
                times.add(v)
                if len(times)>400001:raise ValueError("キーが多いため検査区間を分割してください")
    return merge_samples(times,div),div


def merge_samples(times,div):
    # Also used for comparisons with an extra grid. E.g. 10.4 and a Blender
    # key at 10.3999996 cannot define a meaningful second derivative.
    result=[]
    for t in sorted(times):
        if result and t-result[-1]<1e-6:
            if t*div==round(t*div):result[-1]=int(t) if t==int(t) else t
            continue
        result.append(int(t) if t==int(t) else t)
    return result


def plan(meta,frames,overrides):
    names=set(meta.get("scene_props",[]))|set(meta.get("grasp_props",[]))
    pairs={}
    for mapping in (frames,overrides):
        for key,frame in mapping.items():
            for c in frame.get("planes",{}).values():
                if c.get("object"):names.add(c["object"])
                if c.get("grasp")=="box-side":pairs.setdefault(c["object"],[]).append(float(key))
    for c in meta.get("contact_plan",[]):
        if c.get("object"):names.add(c["object"])
        if c.get("grasp")=="box-side":pairs.setdefault(c["object"],[]).extend([c["first"],c["last"]])
    return names,{name:(min(v),max(v)) for name,v in pairs.items()}


def contracts(meta,f,frame,missing):
    for j,c in enumerate(meta.get("contact_plan",[])):
        if c["first"]<=f<=c["last"]:
            got=frame.get("planes",{}).get(str(j),{})
            if any(got.get(k)!=c.get(k) for k in ("role","object","grasp","pad")):
                missing.add("予定された接触指定が欠落または変更 "+str(j)+" "+c["role"])


def support(audit,f,scene,graph,holds,hands,props,metres,required,missing):
    for name,(a,b) in holds.items():
        if a<=f<=b:
            if len(hands)!=2 or any(x["object"]!=name for x in hands.values()):
                missing.add("箱の保持中に両手の測定が欠落 "+name)
            continue
        required["box_support"]+=1
        obj=scene.objects.get(name)
        if not obj or obj.type!="MESH":continue
        ev=obj.evaluated_get(graph)
        v=transform(ev.matrix_world,coords(ev.data))
        if len(v)!=8:missing.add("箱の底面を同定できません "+name);continue
        bottom=v[v[:,2]<=v[:,2].min()+.0001/metres]
        if len(bottom)!=4:missing.add("箱の底面が傾いています "+name);continue
        xy=np.vstack([bottom[:,:2],bottom[:,:2].mean(0)])
        candidates=[]
        for prop in props:
            if prop==name:continue
            patch=support_patch(scene.objects[prop].evaluated_get(graph))
            if patch is None:continue
            level,tri=patch
            if inside_patch(xy,tri).all():
                candidates.append((float(abs(bottom[:,2].min()-level)*metres*1000),prop))
        audit.record("box_support",f,name,0 if candidates and min(candidates)[0]<=1. else 1,0,
                     "unsupported",support=min(candidates)[1] if candidates else None,
                     gap_mm=round(min(candidates)[0],4) if candidates else None)


def pressure(audit,f,role,cue,goal,stacks,ev,normal,point,metres,required,missing):
    pad=cue.get("pad")
    # Older planar cues did not label pads. Limit inference to a hand aimed
    # into an object or horizontal support, never hand-to-hand finger poses.
    if not pad and goal.get("palm") and (ev or normal.z>.99) and Vector(goal["palm"]).dot(normal)<-.96:pad="palm"
    if not pad:return
    zones=["palm","index","middle","ring","pinky"] if pad=="palm" else [pad]
    if pad=="digits":zones=["digits"]
    required["pad_gap"]+=len(zones)
    required["pad_depth"]+=1
    signed={}
    for k,clouds in stacks.items():
        if not clouds:continue
        cloud=np.concatenate(clouds)
        if ev:
            bounds=np.array(ev.bound_box)
            local=transform(ev.matrix_world.inverted_safe(),cloud)
            axis=int(np.argmax(np.abs(np.asarray(ev.matrix_world.to_3x3().transposed()@normal))))
            dims=[i for i in range(3) if i!=axis]
            valid=((local[:,dims]>=bounds.min(0)[dims]-1e-6)&(local[:,dims]<=bounds.max(0)[dims]+1e-6)).all(1)
            cloud=cloud[valid]
        if len(cloud):signed[k]=float(((cloud-np.asarray(point))@np.asarray(normal)).min()*metres*1000)
    if not signed:missing.add("接触面の範囲内に手がありません "+role);return
    if pad=="digits":
        values=[signed[k] for k in ("index","middle","ring","pinky") if k in signed]
        if values:signed["digits"]=min(values)
    audit.record("pad_depth",f,role,max(0.,-min(signed.values())),.5,"mm",component=pad)
    for k in zones:
        if k not in signed:missing.add("部位が面外または未対応 "+role+" "+k);continue
        audit.record("pad_gap",f,role,abs(signed[k]),min(cue["mm"],3.),"mm",component=k,
                     gaps_mm={key:round(x,3) for key,x in signed.items()})


def lower_body(audit,f,parts,metres,base,known,required,missing,segmented):
    pairs=[("thigh.L","thigh.R")]
    for s in "LR":
        pairs.extend([("torso","lower."+s),("head","arm."+s)])
        for t in "LR":
            pairs.extend([("hand."+s,"thigh."+t),("forearm."+s,"thigh."+t),("hand."+s,"lower."+t)])
        if known:
            for link in ("thigh."+s,"lower."+s):
                if segmented:required["leg_floor"]+=1
                if link in parts:
                    z=min(q.lo[2] for q in parts[link])
                    audit.record("leg_floor",f,link,max(0.,(base-z)*metres*1000),.5,"mm")
        hand="hand."+s
        if known and hand in parts:
            z=min(q.lo[2] for q in parts[hand])
            audit.record("hand_floor",f,hand,max(0.,(base-z)*metres*1000),.5,"mm")
    for a,b in pairs:
        if segmented:required["lower_surface"]+=1
        if a in parts and b in parts:
            audit.record("lower_surface",f,a,count_pairs(parts,a,b),0,"triangle_pairs",component=b)
        elif segmented:missing.add("身体表面を測れません "+a+" / "+b)


def skin_drift(audit,f,limb,ev,clouds,metres,anchors,required,missing):
    # Keep the same vertex IDs. The closest vertex can change while a finger
    # slides across the side, even when its distance to the box is constant.
    from box_grip import side_distances
    scale=np.asarray(ev.matrix_world.to_scale())*metres*1000
    bounds=np.asarray(ev.bound_box)
    center=(bounds.max(0)+bounds.min(0))*.5
    half=(bounds.max(0)-bounds.min(0))*.5*scale
    inv=ev.matrix_world.inverted_safe()
    for k,pts in clouds.items():
        required["box_skin_drift"]+=1
        v=(transform(inv,np.concatenate(pts))-center)*scale
        side=side_distances(v,half,1 if limb.endswith(".L") else -1)
        top=np.maximum(abs(v)-half,0.)
        top[:,2]=v[:,2]-half[2]
        eligible=(np.minimum(side,np.linalg.norm(top,axis=1))<=3.)
        start,initial=anchors.setdefault((ev.name,limb,k),(v,eligible))
        if v.shape!=start.shape or not initial.any():
            missing.add("保持開始時の接触頂点を追跡できません "+limb+" "+k)
            continue
        dist=np.linalg.norm(v[initial]-start[initial],axis=1)
        audit.record("box_skin_drift",f,limb,float(dist.max()),3.,"mm",component=k,
                     vertices=int(len(dist)),still_near=int(sum(eligible&initial)))


def palm_patch(audit,f,limb,ev,patches,metres,required):
    required["box_patch"]+=1
    if not patches:return
    m=ev.matrix_world
    factor=np.asarray(m.to_scale())*metres*1000
    box=np.asarray(ev.bound_box)
    low,hi=box.min(0)*factor,box.max(0)*factor
    edge=hi[0] if limb.endswith(".L") else low[0]
    low[0],hi[0]=edge-3,edge+3
    total=0.
    for patch in patches:
        pos=transform(m.inverted_safe(),patch.xyz)*factor
        total+=area(pos[np.asarray(patch.faces)],low,hi)
    # Reject effectively point-like patches. This is an animation warning,
    # not a friction or anatomical loading limit.
    audit.record("box_patch",f,limb,max(0.,1.-total),0.,"mm² deficit",area_mm2=round(total,6))


def clip(poly,axis,direction,hi):
    # Sutherland-Hodgman in box-local mm. Measure the actual curved skin patch,
    # not the size of its shadow and not the convex hull of disconnected pads.
    result=[]
    p=poly[-1]
    a=p[axis]*direction-hi
    for q in poly:
        b=q[axis]*direction-hi
        if (a<=0)!=(b<=0):
            result.append(p+(q-p)*(a/(a-b)))
        if b<=0:result.append(q)
        p,a=q,b
    return result


def area(tri,low,high,*,project=None):
    keep=((tri.max(1)>=low)&(tri.min(1)<=high)).all(1)
    tri=tri[keep]
    if not len(tri):return 0.
    inside=((tri>=low)&(tri<=high)).all((1,2))
    faces=list(tri[inside])
    for f in tri[~inside]:
        poly=f
        for i in range(3):
            if len(poly)<3:break
            if f[:,i].max()>high[i]:poly=clip(poly,i,1,high[i])
            if len(poly)>=3 and f[:,i].min()<low[i]:poly=clip(poly,i,-1,-low[i])
        for i in range(2,len(poly)):faces.append([poly[0],poly[i-1],poly[i]])
    if not len(faces):return 0.
    a,b,c=np.moveaxis(np.asarray(faces),1,0)
    normal=np.cross(b-a,c-a)
    if project is not None:return float(np.abs(normal[:,project]).sum())*.5
    return float(np.linalg.norm(normal,axis=1).sum())*.5


