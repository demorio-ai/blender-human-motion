"""Rest-shape measurements for external bipeds. No edit-mode or pose changes."""
import math
from collections import defaultdict
import bpy
import numpy as np
from rig import SIDES, DIGITS

PARTS = ("thigh", "shin", "foot", "upper_arm", "forearm", "hand")
CORE = ("hips", "head", *(f"{k}.{s}" for s in SIDES for k in PARTS))


def skin_groups(r, obj):
    """Use dominant deform weights. Keep unsupported vertices out of measurements."""
    roles = {name:key for key,name in r.names.items()}
    groups = {}
    for group in obj.vertex_groups:
        name = group.name
        # Fingers, shoes and twist chains sometimes have weighted terminal helpers.
        if name in r.parents and name not in roles:
            parent = r.parents[name]
            if parent in roles and roles[parent].split(".")[0] in ("foot","toe","head","forearm","hand"):
                name = parent
        key = roles.get(name)
        if key:
            base, _, side = key.partition(".")
            if base.rstrip("123") in DIGITS:
                key = "digits."+side
            elif base == "toe":
                key = "foot."+side
            elif base in ("spine","chest","neck","hips"):
                key = "torso"
            groups[group.index] = key
    result = defaultdict(list)
    deform={g.index for g in obj.vertex_groups if g.name in r.parents}
    for v in obj.data.vertices:
        best = max((g for g in v.groups if g.group in deform), key=lambda g:g.weight, default=None)
        if best and best.weight > 0 and best.group in groups:
            result[groups[best.group]].append(v.index)
    return {k:np.asarray(v, dtype=np.int32) for k,v in result.items()}


def skinned(r):
    return [ob for ob in bpy.context.scene.objects if ob.type=="MESH"
            and ob.find_armature()==r.obj and len(ob.data.vertices) and not ob.hide_viewport]


def geometry(r):
    from contact import coords,transform
    result = defaultdict(list)
    for ob in skinned(r):
        groups = skin_groups(r,ob)
        if groups:
            vertices = transform(r.obj.matrix_world.inverted_safe() @ ob.matrix_world,coords(ob.data))
            for k,ids in groups.items():
                result[k].append(vertices[ids])
    return {k:np.concatenate(v) for k,v in result.items()}


def chain_issues(r):
    problems = sorted(set(CORE)-r.names.keys() | set(r.ambiguous))
    for s in SIDES:
        for roles in (("hips","thigh."+s,"shin."+s,"foot."+s),
                      ("hips","upper_arm."+s,"forearm."+s,"hand."+s),
                      ("hips","head")):
            for a,b in zip(roles,roles[1:]):
                if a in r.names and b in r.names:
                    bones = r.obj.data.bones
                    if (bones[r.names[a]] not in bones[r.names[b]].parent_recursive or
                            (r.point(a)-r.point(b)).length<1.e-6):
                        problems.append(b)
    if r.calibrated:
        for k in ("upper_arm","thigh"):
            if all(k+"."+s in r.names for s in SIDES):
                if (r.point(k+".L")-r.point(k+".R")).dot(r.left)<=0:
                    problems.append(k+" L/R")
    return sorted(set(problems))


def axes(r,prox,mid,end):
    """Measure the rest bend plane and joint-local reference axis, retaining unknowns."""
    a,b,c=[r.point(k) for k in (prox,mid,end)]
    u,v=b-a,c-b
    if min(u.length,v.length)<1.e-7:return {"source":"degenerate"}
    axis=u.normalized().cross(v.normalized())
    reliability=axis.length
    # A straight bind pose does not identify a hinge plane. Report the reference
    # frame for FK only, without claiming to know that person's neutral angle.
    source="rest_plane" if reliability>.045 else "reference_only"
    if source!="rest_plane":
        ax=r.left if prox.startswith("thigh.") else r.up
        axis=u.cross(ax.cross(u))
    if axis.length<1.e-8:return {"source":"unspecified"}
    n=axis.normalized()
    return dict(source=source,bend_sine=reliability,axis_local=list(r.rot[r.names[mid]].inverted() @ n),
                axis_armature=list(n),rest_angle_deg=math.degrees(u.angle(v)))


def measure(r,body_type="auto"):
    """Metric body dimensions plus solver quantities, independent of bone-tail naming."""
    issues = chain_issues(r)
    result = dict(schema=2, missing_or_conflicting=issues, ready=False,
                  head_units=None, height_m=None, sides={}, warnings=[],
                  scale_source="unavailable", naturalness="not_rated")
    from character import policy
    result["policy"]=policy(result,body_type)
    if not r.calibrated:
        return result
    world = r.obj.matrix_world.to_3x3()
    unit = bpy.context.scene.unit_settings.scale_length
    scale = (world @ r.up).length*unit
    result["m_per_local_up"] = scale
    if scale<=1e-9 or world.determinant()<=0:
        result["warnings"].append("軸の反転またはゼロスケールを確認")
        return result
    uniform = all(abs((world@a).length*unit/scale-1)<.001 for a in
                  (r.left,r.front,(r.up+r.left).normalized(),(r.up+r.front).normalized(),
                   (r.left+r.front).normalized()))
    upright = (world @ r.up).normalized().z>.999
    if not uniform or not upright:
        result["warnings"].append("歩行には鉛直で等方スケールのリグが必要")
    def distance(a,b):
        return (world @ (r.point(a)-r.point(b))).length*unit
    if all("upper_arm."+s in r.names for s in SIDES):
        result["shoulder_span_m"]=distance("upper_arm.L","upper_arm.R")
        shoulder=(r.point("upper_arm.L")+r.point("upper_arm.R"))*.5
        result["torso_m"]=(world @ (shoulder-r.point("hips"))).length*unit
    result["hip_span_m"]=distance("thigh.L","thigh.R")
    parts = geometry(r)
    up = np.array(r.up)
    for side in SIDES:
        item=result["sides"][side]={}
        for name,keys in (("arm",("upper_arm","forearm","hand")),("leg",("thigh","shin","foot"))):
            a,b,c=(k+"."+side for k in keys)
            if all(x in r.names for x in (a,b,c)):
                l1,l2=distance(a,b),distance(b,c)
                item[name+"_m"]=l1+l2
                item[name+"_segments_m"]=[l1,l2]
                item[name+"_hinge"]=axes(r,a,b,c)
                item[name+"_reach_m"]=[abs(l1-l2),l1+l2]
        item["hand_reference"]=r.palm_reference(side)
        sleeve=parts.get("forearm."+side)
        if sleeve is not None and all(k+"."+side in r.names for k in ("hand","forearm")):
            start=r.point("forearm."+side)
            axis=np.array((r.point("hand."+side)-start).normalized())
            rel=sleeve-np.array(start)
            item["forearm_radius_m"]=float(np.percentile(np.linalg.norm(rel-np.outer(rel@axis,axis),axis=1),95))*scale
        palm=parts.get("hand."+side)
        if palm is not None and "hand."+side in r.names:
            radii=np.linalg.norm((palm-np.array(r.point("hand."+side))) @ np.array(world).T,axis=1)
            item["hand_radius_m"]=float(np.percentile(radii,95))*unit
        item["digits"]=sum(f"{d}{n}.{side}" in r.names for d in DIGITS for n in range(1,4))
        shoe = parts.get("foot."+side)
        if shoe is not None and len(shoe)>=3 and "foot."+side in r.names:
            local = (shoe-np.array(r.point("foot."+side))) @ np.array([r.left,r.front,r.up]).T
            item.update(sole_m=float(-local[:,2].min()*scale),
                        shoe_length_m=float(np.ptp(local[:,1])*(world@r.front).length*unit),
                        shoe_width_m=float(np.ptp(local[:,0])*(world@r.left).length*unit),
                        sole_points=len(shoe))
    head=parts.get("head")
    soles=[parts.get("foot."+s) for s in SIDES]
    if head is not None and len(head)>=3 and all(x is not None and len(x)>=3 for x in soles):
        bottom=min(float((x@up).min()) for x in soles)
        crown=float((head@up).max())
        base=r.point("head").dot(r.up)
        if crown>base>bottom and base>r.point("hips").dot(r.up):
            result.update(scale_source="rest_skin",height_m=(crown-bottom)*scale,
                          head_units=(crown-bottom)/(crown-base),head_span_m=(crown-base)*scale)
            result["warnings"].append("頭身は頭の骨の起点から髪・装飾を含む上端までの外形推定")
    if result["height_m"] is None:
        result["warnings"].append("頭部か靴底の形状を確認できず頭身は未測定")
    config=result["policy"]=policy(result,body_type)
    if issues:
        return result
    arm=min(p["arm_m"] for p in result["sides"].values())
    leg=min(p["leg_m"] for p in result["sides"].values())
    result["torso_height_ratio"]=result["torso_m"]/result["height_m"] if result["height_m"] else None
    result.update(ready=uniform and upright, arm_leg_ratio=arm/leg,
                  mass_model="standard_segment_fractions",
                  leg_height_ratio=leg/result["height_m"] if result["height_m"] else None)
    # The envelope comes from the actual hand and hip area. Do not use the
    # crown as the scale for walking, even when the height estimate is valid.
    pad=0.
    h=r.point("hips")
    for key in ("torso","thigh.L","thigh.R"):
        if key in parts:
            x=parts[key]-np.array(h)
            y=x[np.abs(x@up)<.27*leg/scale]
            if len(y):pad=max(pad,float(np.percentile(abs(y@np.array(r.left)),98))*scale)
    result["pelvis_half_width_m"]=pad or None
    hand_pad=max(x.get("hand_radius_m",0.) for x in result["sides"].values())
    result["fit"]={"step_m":config["step_ratio"]*leg, "lift_m":.103*leg,
                   "neutral_hand_lateral_m":max(pad+max(.19*arm,.45*hand_pad),.5*result["shoulder_span_m"]+.16*arm),
                   "support_tolerance_mm":min(5.,leg*6.)*config["support_factor"],
                   "palm_tolerance_mm":min(6.,max(2.,arm*0.016*1000))*config["support_factor"],
                   "balance_tolerance_m":min(.018*r.height*scale,.042*leg)*config["support_factor"]}
    if result["head_units"] is not None and result["head_units"]<4:
        result["warnings"].append("頭部が大きいため成人の体節質量による重心は参考値")
    return result

# Optional animation limits, in the inspector's anatomical coordinates.
# Blender CUSTOM/LOCAL limit rotations are not the same measurements.
LIMITS={"wrist_flexion","wrist_deviation","wrist_twist","elbow_flexion","head_pitch","head_yaw"}


def validate_limits(data):
    if not isinstance(data,dict) or not data or set(data)-LIMITS:
        raise ValueError("体格別の関節名を確認してください")
    for key,pair in data.items():
        if (not isinstance(pair,list) or len(pair)!=2 or
                not all(type(v) in (float,int) and -180<=v<=180 for v in pair)
                or pair[0]>=pair[1]):
            raise ValueError("体格別の角度は最小・最大の順に度で指定 "+key)
    return data


def check_lengths(audit,profile,world,f,p,unit_m):
    r=audit.r
    transform=world.to_3x3()
    for s in SIDES:
        side=profile["sides"].get(s,{})
        for label,a,b in (("arm","upper_arm.","hand."),("leg","thigh.","foot.")):
            distance=side.get(label+"_m")
            if distance and profile["ready"]:
                actual=(transform @ (p.point(b+s)-p.point(a+s))).length*unit_m
                audit.record("chain_stretch",f,b+s,actual,distance*1.01,"m",
                             component=label,rest_m=distance)


def check_surfaces(audit,f,parts,required,missing):
    from contact import count_pairs
    pairs=[("lower.L","lower.R")]
    for s in SIDES:
        pairs.append(("hand."+s,"forearm."+s))
        for other in SIDES:
            pairs.append(("forearm."+s,"lower."+other))
    for a,b in pairs:
        required["fit_surface"]+=1
        if a in parts and b in parts:
            audit.record("fit_surface",f,a,count_pairs(parts,a,b),0,"triangle_pairs",component=b)
        else:
            missing.add("未測定の面 "+a+" / "+b)


def head_angles(r,p):
    # Relative to the chest delta and bind axes, not the head controller's roll.
    forward=p.delta("chest").inverted() @ (p.delta("head") @ r.front)
    left,front,up=(forward.dot(axis) for axis in (r.left,r.front,r.up))
    return {"head_pitch":math.degrees(math.atan2(-up,math.hypot(left,front))),
            "head_yaw":math.degrees(math.atan2(left,front))}
