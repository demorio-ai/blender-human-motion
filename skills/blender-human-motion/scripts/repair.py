import json
import math
from collections import Counter, defaultdict
import bpy
from mathutils import Vector
from animation import action_meta, curves, ensure_writable, evaluated_pose, linearize, write_rotation
from audit import inspect, hand_angles, shin_overlap
from controls import digit_vector, finger_axis, foot_lock, orient_hand, pinch_tips
from elbow import arm_roles, fit_guide
from intent import ANATOMY
from legs import calibration, measure, project_leg, set_angles
from rig import DIGITS, SIDES, IDENTITY, ZERO, Pose, clamp, rotate, solve_limb, unit


def grip_coverage(before,after):
    """Never erase a measured finger or hide drift below the alert threshold."""
    lost=set()
    regressed=0
    prior=before.get("object_grips",[])
    actual=after.get("object_grips",[])
    if len(prior)!=len(actual):lost.add("保持条件の件数が変化")
    for x,y in zip(prior,actual):
        if any(x.get(k)!=y.get(k) for k in ("object","side","digits","start","end","samples","gap_mm","slip_mm")):
            lost.add("保持条件または測定時点が変化")
        for digit,z in x["zones"].items():
            w=y["zones"].get(digit,{})
            for k,n in (("max_gap_mm","samples"),("max_slip_mm","slip_samples")):
                if w.get(n,0)<z.get(n,0) or z.get(k) is not None and w.get(k) is None:
                    lost.add("指と物の接点の測定不足 "+x["object"]+" / "+digit)
                elif z.get(k) is not None and w[k]>z[k]+.01:
                    regressed+=1
    return lost,regressed

def outcomes(before,after):
    def ids(report):
        return {(x["frame"],x["code"],x["role"],x["component"],x.get("object","")):x for x in report["issues"]}
    a,b = ids(before),ids(after)
    fixed,new = a.keys()-b.keys(),b.keys()-a.keys()
    protected = {"digit_surface","hand_fold","pinch_surface","pinch_cross","fist_gap","support_gap","sole_patch","wrist_seam","box_palm","box_thumb","box_fingers","box_thumb_top","box_arm","palm","finger","finger_surface","foot_slide","ground","sole_depth","sole_gap","seat_depth",
                 "seat_gap","return_snap","stance_drift","contact_gap","pinch_gap","leg_posture","elbow_guide",
                 "limb_surface","prop_surface","grasp_clearance","cup_digit","trajectory","surface_distance","surface_drift",
                 "hand_support_height","hand_support_drift"}
    import integrity,offer_check
    protected.update(integrity.RULES)
    protected.update(offer_check.RULES)
    import lift_motion
    protected.update(lift_motion.RULES)
    import box_rest
    protected.update(box_rest.RULES)
    import arm_return
    protected.update(arm_return.RULES)
    import hand_clearance
    protected.update(hand_clearance.RULES)
    import grip_surface
    protected.update(grip_surface.RULES)
    import object_grip
    protected.update(object_grip.RULES)
    protected.add("stance_shift")
    protected.update(("finger_opening","digit_gain","box_penetration"))
    import body_shape
    protected.update(body_shape.RULES)
    from digit_surface import altered
    pair_changes = {k for k in a.keys() & b.keys()
                    if k[1] in ("digit_surface","hand_fold") and altered(a[k],b[k])}
    regressions = sum(k[1] in protected and (k not in a or k in pair_changes or b[k]["value"]>a[k]["value"]+1e-4) for k in b)
    continuity = sum(k[1] in ("rotation_jump","acceleration") for k in new)
    lost=set(after.get("coverage",{}).get("missing",[]))-set(before.get("coverage",{}).get("missing",[]))
    lost.update(body_shape.lost(before,after))
    absent,slip=grip_coverage(before,after)
    lost.update(absent)
    regressions+=slip
    for axis, ref in before.get("leg_components", {}).items():
        remaining=after.get("leg_components",{}).get(axis)
        if not remaining or set(remaining["uncompared"])-set(ref["uncompared"]):
            lost.add("脚の比較を失った "+axis)
    return {"before_findings":len(a),"after_findings":len(b),"resolved":len(fixed),"introduced":len(new),"lost_coverage":sorted(lost),
            "success_rate":len(fixed)/len(a) if a else None,"new_findings_per_original":len(new)/len(a) if a else None,
            "new_errors":sum(b[k]["severity"]=="error" for k in new),"intent_regressions":regressions,
            "new_continuity_findings":continuity,
            **({"changed_hand_contacts":[list(k) for k in sorted(pair_changes)]} if pair_changes else {})}


def bounded_wrist(p,s,style,recommended=False):
    r = p.rig
    role = "hand."+s
    flex,dev,tw = hand_angles(r,p,s)
    limits=ANATOMY["families"]["wrist"]["recommended" if recommended else "reference"]
    flo,fhi=limits["flexion"]
    dlo,dhi=limits["deviation"]
    f=clamp(flex,flo*style,fhi*style)
    d=clamp(dev,dlo*style,dhi*style)
    ratio=math.hypot(f/(fhi if f>=0 else -flo),d/(dhi if d>=0 else -dlo))
    factor = max(1,ratio/style)
    f,d = f/factor,d/factor
    set_wrist_angles(p,s,f,d,clamp(tw,-16*style,16*style))


def set_wrist_angles(p,s,f,d,roll):
    role="hand."+s
    long,norm,radial = p.rig.palm_axes(s)
    flexion,deviation=math.radians(f),math.radians(d)
    aim=(long*math.cos(flexion)+norm*math.sin(flexion))*math.cos(deviation)+radial*math.sin(deviation)
    rel = long.rotation_difference(aim) @ rotate(long,roll)
    p.set_delta(role,p.parent_delta(role) @ rel)


def single_wrist_bend(r,poses,first,before,constraints,metadata,style):
    """Fallback for a single untagged flexion peak during continuing forearm roll.

    Keep the endpoint orientations, deviation and roll; reduce only the
    flexion excursion above the smoothly interpolated endpoint angles.
    No inferred target or replacement of a complex, directed performance.
    """
    if (metadata or before["coverage"]["missing"] or len(poses)<7 or len(poses)>241 or
        any(k not in ("sample_hz","half_frames","floor_z","protect","check_digit_surfaces",
                      "check_sole_patches","require_leg_reference") for k in constraints)):
        return []
    issues=before["issues"]
    wrists={x["role"] for x in issues if x["code"]=="rom" and x["component"]=="wrist_flexion"}
    if len(wrists)!=1:return []
    role=next(iter(wrists))
    if (role in constraints.get("protect",[]) or any(x["role"]!=role or
            x["code"] not in ("rom","lower_surface","wrist_coupling") or
            x["code"]=="rom" and x["component"]!="wrist_flexion" for x in issues)):
        return []
    side=role[-1]
    if r.palm_reference(side)!="pinky1":return []
    samples=[hand_angles(r,p,side) for p in poses]
    flex=[q[0] for q in samples]
    peak=max(range(len(flex)),key=lambda i:abs(flex[i]))
    direction=1 if flex[peak]>0 else -1
    limits=ANATOMY["families"]["wrist"]["recommended"]
    envelope=abs(limits["flexion"][int(direction>0)])*style
    if (not 2<=peak<=len(flex)-3 or max(abs(flex[0]),abs(flex[-1]))>.25*envelope
        or any(abs(f)>150 or abs(d)>abs(limits["deviation"][int(d>0)])*style or
               abs(t)>20*style for f,d,t in samples)):
        return []
    if any(direction*(b-a)*(1 if i<peak else -1)<-.02 for i,(a,b) in enumerate(zip(flex,flex[1:]))):
        return []
    contact=any(x["code"]=="lower_surface" for x in issues)
    anchors=[]
    for i in range(len(flex)):
        u=i/(len(flex)-1)
        anchors.append(flex[0]+(flex[-1]-flex[0])*u*u*(3-2*u))
    amp=abs(flex[peak]-anchors[peak])
    if amp<1.e-6:return []
    # A measured contact on the approach or exit requires clearance there.
    # Attenuate those portions more than the high point. Keep the sign.
    weights=[(v-base)*(abs(v-base)/amp)**(2 if contact else 0) for v,base in zip(flex,anchors)]
    scale=1.
    for (_,d,_),base,w in zip(samples,anchors,weights):
        deviation=d/(limits["deviation"][int(d>0)]*style)
        safe=envelope*math.sqrt(max(0,1.-deviation**2))
        if abs(w)>1.e-6:scale=min(scale,(safe-abs(base))/abs(w))
    if not 0.<scale<1.:return []
    curve=[base+w*scale for base,w in zip(anchors,weights)]
    if max(range(len(curve)),key=lambda i:abs(curve[i]))!=peak:return []
    for i in range(1,len(poses)-1):
        _,d,tw=samples[i]
        set_wrist_angles(poses[i],side,curve[i],d,tw)
    return [{"role":role,"first":first,"last":first+len(poses)-1,
             "peak":first+peak,"flexion_only":True,"gain":scale,"contact":contact}]


def shape_wrist_excursions(r,poses,rows,first,metadata,style):
    """Compress a complete bend without introducing two false peaks.

    Only consider an out-of-bounds excursion bracketed by two relaxed poses.
    Do not cross explicit targets or a rotation discontinuity. A monotone
    rational curve preserves timing and has unit slope where it joins the take.
    """
    results=[]
    ref=ANATOMY["families"]["wrist"]["recommended"]
    for s in SIDES:
        role="hand."+s
        faults={f-first for f,items in rows.items() for x in items
                if x["role"]==role and x["code"] in ("rom","wrist_coupling")}
        if not faults:continue
        samples=[]
        for i,p in enumerate(poses):
            f,d,tw=hand_angles(r,p,s)
            weight=metadata.get(str(first+i),{}).get("style",1)*style
            v=math.hypot(f/abs(ref["flexion"][int(f>0)]),d/abs(ref["deviation"][int(d>0)]),
                         tw/abs(ref["twist"][int(tw>0)]))/max(.01,weight)
            samples.append((v,f,d,tw))
        onset=.75
        left=0
        while left<len(samples):
            if samples[left][0]<=onset:
                left+=1
                continue
            right=left
            while right<len(samples) and samples[right][0]>onset:right+=1
            active=range(left,right)
            if (left and right<len(samples) and not faults.isdisjoint(active)
                and not any(metadata.get(str(first+i),{}).get("targets",{}).get(s) for i in active)
                and not any(abs(v)>150 for i in active for v in samples[i][1:])):
                for i in active:
                    v,f,d,tw=samples[i]
                    gain=(1-(1-onset)**2/(v+1-2*onset))/v
                    set_wrist_angles(poses[i],s,f*gain,d*gain,tw*gain)
                results.append({"role":role,"first":first+left,"last":first+right-1})
            left=right
    return results


def local_adjust(p,issue):
    r = p.rig
    role = issue["role"]
    component = issue["component"]
    s = role[-1]
    value = issue["angle_deg"]
    lo,hi = issue["allowed"]
    if component in ("hip_flexion","knee_flexion"):
        joint = component.split("_")[0]
        flex,frontal,internal = measure(p,joint,s)
        if flex is not None and internal is not None:
            offset = (calibration(r,joint,s) or {}).get("rest_flexion",0)
            set_angles(p,joint,s,clamp(flex+offset,lo+2,hi-2)-offset,frontal,internal)
        return
    diff = clamp(value,lo+2,hi-2)-value
    rel = p.parent_delta(role).inverted() @ p.delta(role)
    if component=="forearm_twist":
        v = unit(r.point("hand."+s)-r.point(role))
        rel = rel @ rotate(v,diff)
    else:
        directions = {"elbow_flexion":("hand",r.front),"ankle_flexion":("toe",r.up)}
        if component=="finger_flexion":
            digit = role.split(".")[0][:-1]
            axis = finger_axis(r,digit,int(role.split(".")[0][-1]),s)
        elif component in directions:
            child,bend = directions[component]
            direction=(r.point(role)-r.point("upper_arm."+s) if component=="elbow_flexion"
                       else r.point(child+"."+s)-r.point(role))
            axis = direction.cross(bend)
        else:
            return
        rel = rotate(axis,diff) @ rel
    p.set_delta(role,p.parent_delta(role) @ rel)


def correct_frame(p,rows,world,frame_meta,style,floor_z=0):
    r = p.rig
    foot_goals = {}
    planted = set()
    for s in SIDES:
        role = "foot."+s
        if role not in r.names: continue
        foot_goals[s] = [p.point(role).copy(),p.delta(role).copy()]
        if "contacts" in frame_meta:
            contact = s in frame_meta["contacts"]
        else:
            mark = "toe."+s if "toe."+s in r.names else role
            height = (world @ p.point(mark)).z - max(0,(world.to_3x3() @ r.point(mark)).z) - floor_z
            contact = abs(height) < .018*r.height*sum(world.to_scale())/3
        if contact: planted.add(s)
    slide_rows = {x["role"][-1]:x for x in rows if x["code"]=="foot_slide"}
    if set(slide_rows)==set(SIDES) and not frame_meta.get("dynamic",False):
        displacements = []
        for s in SIDES:
            row = slide_rows[s]
            delta = Vector(row["anchor"])-world @ p.point(row["landmark"])
            delta.z = 0
            displacements.append(delta)
        if (displacements[0]-displacements[1]).length < .012*r.height*sum(world.to_scale())/3:
            # Equal drift under both planted feet is a common root translation. Reversing it
            # preserves the original knee and ankle pose; individual IK handles any residual.
            correction = world.to_3x3().inverted() @ ((displacements[0]+displacements[1])*.5)
            name = r.names["hips"]
            p.loc[name] += (p.parent_delta("hips") @ r.rot[name]).inverted() @ correction
            p.cache.clear()
            for s in SIDES: foot_goals[s][0] = p.point("foot."+s).copy()
    balance = next((x for x in rows if x["code"]=="balance"),None)
    seat=next((x for x in rows if x["code"] in ("seat_depth","seat_gap")),None)
    if seat:
        z=world.to_3x3().inverted() @ Vector((0,0,seat["offset_z"]))
        name=r.names["hips"]
        p.loc[name]+=(p.parent_delta("hips") @ r.rot[name]).inverted() @ z
        p.cache.clear()
    if balance:
        dx,dy = balance["correction"]
        shift = world.to_3x3().inverted() @ Vector((dx,dy,0))*.75
        name = r.names["hips"]
        p.loc[name] += (p.parent_delta("hips") @ r.rot[name]).inverted() @ shift
        p.cache.clear()
    for row in rows:
        code,role = row["code"],row["role"]
        s = role[-1]
        if code=="foot_slide":
            mark = world @ p.point(row["landmark"])
            delta = Vector(row["anchor"])-mark
            delta.z = 0
            foot_goals[s][0] += world.to_3x3().inverted() @ delta
        elif code in ("sole_depth","sole_gap") or (code=="ground" and not any(
                v["role"]==role and v["code"] in ("sole_depth","sole_gap") for v in rows)):
            foot_goals[s][0] += world.to_3x3().inverted() @ Vector((0,0,row["offset_z"]))
        elif code=="pinch_gap": pinch_tips(p,s,1)
        elif code in ("body_overlap","prop_overlap","contact_gap") and s in SIDES:
            roles = [k+"."+s for k in ("upper_arm","forearm","hand")]
            if not role.startswith("shin") and all(k in r.names for k in roles):
                elbow = p.point(roles[1])-p.point(roles[0])
                old_hand = p.delta(roles[2])
                solve_limb(p,roles,p.point(roles[2])+Vector(row["push"])*1.05,elbow,r.front)
                p.set_delta(roles[2],old_hand)
    for s,(goal,q) in foot_goals.items():
        if (balance or seat or any(x["role"].endswith("."+s) and x["code"] in ("foot_slide","ground","sole_depth","sole_gap") for x in rows)) and (
                            goal-p.point("foot."+s)).length>1e-5:
            foot_lock(p,s,goal,q,preserve_bend=True)
    for row in rows:
        if row["code"]=="rom" and not row["component"].startswith("wrist"): local_adjust(p,row)
        if row["code"]=="finger_coupling":
            from audit import finger_angle
            d,s = row["role"].split("3.")
            p.joint(row["role"],finger_axis(r,d,3,s),finger_angle(r,p,d,2,s)*ANATOMY["fist_dip_pip_ratio"][d])
    for s in SIDES:
        if any(x["code"]=="leg_posture" and x["role"].endswith("."+s) for x in rows):
            project_leg(p,s,style*frame_meta.get("style",1),s in planted)
        affected = [x for x in rows if x["role"]=="hand."+s]
        target = frame_meta.get("targets",{}).get(s,{})
        if any(x["code"] in ("palm","finger","finger_surface") for x in affected) and target:
            inv = world.to_3x3().inverted()
            palm = inv @ Vector(target["palm"]) if "palm" in target else None
            finger = inv @ Vector(target["finger"]) if "finger" in target else None
            orient_hand(p,s,palm,finger,finger is not None)
        if any(x["code"] in ("rom","wrist_coupling") for x in affected):
            bounded_wrist(p,s,style,recommended=True)
    if len(planted)<2 and any(x["code"]=="body_overlap" and x["role"]=="shin.L" for x in rows):
        # Knee correction itself can separate the shins. Reusing the old
        # collision normal here can push a now-clear leg across the other leg.
        depth, push = shin_overlap(r,p)
        if depth > r.height*.005:
            s = "R" if "L" in planted else "L"
            foot = "foot."+s
            offset = push if s=="L" else -push
            foot_lock(p,s,p.point(foot)+offset,p.delta(foot),preserve_bend=True)


def smooth_flagged_rotations(r,poses,rows,first,metadata):
    intervals=defaultdict(set)
    for frame,issues in rows.items():
        for issue in issues:
            role=issue["role"]
            if issue["code"] not in ("rotation_jump","acceleration") or role not in r.names: continue
            for i in range(max(1,frame-first-2),min(len(poses)-1,frame-first+3)):
                goal=metadata.get(str(first+i),{})
                side=role[-1]
                if side in SIDES:
                    leg=role.startswith(("thigh.","shin.","foot.","toe."))
                    if leg and side in goal.get("contacts",[]): continue
                    if not leg and goal.get("targets",{}).get(side): continue
                intervals[r.names[role]].add(i)
    for name,indices in intervals.items():
        # Symmetric smoothing keeps key times and endpoints; only the detected
        # transitions and their immediate neighbors can change.
        for _ in range(2):
            q=[p.q[name].copy() for p in poses]
            for i in indices:
                midpoint=q[i-1].slerp(q[i+1],.5)
                poses[i].q[name]=q[i].slerp(midpoint,.5)
                poses[i].cache.clear()
    return set(intervals)


def retry_continuity(r, poses, first, frame_meta, editable, before, after, inspect_candidate,anchors):
    """Recheck local acceleration at the edges of a corrected leg or wrist interval."""
    keys = {(x["code"],x["role"],x["frame"]) for x in before["issues"]}
    rows = defaultdict(list)
    for x in after["issues"]:
        key = x["code"],x["role"],x["frame"]
        if (x["code"] in ("acceleration","rotation_jump") and x["role"].startswith(("shin.","thigh.","hand."))
                and r.names.get(x["role"]) in editable and key not in keys):
            rows[round(x["frame"])].append(x)
    if not rows:
        return after, None
    names = {r.names[x["role"]] for hits in rows.values() for x in hits}
    saved = [{n:p.q[n].copy() for n in names} for p in poses]
    changed = smooth_flagged_rotations(r,poses,rows,first,frame_meta)
    if not changed:
        return after, None
    # Preserve the neighbouring keys outside the interval and soften
    # only the detected overshoot. Large smoothing weights can push the
    # remaining keys across a posture-dependent boundary.
    projected={(x["frame"],x["bone"]) for x in before["issues"] if x["code"]=="leg_posture"}
    thighs={r.names.get("thigh."+s) for s in SIDES}
    for i,p in enumerate(poses):
        for n in changed:
            if n in thighs:
                # Leaving an already projected frame alone also preserves
                # both the changing axis reference and its clearance.
                if (first+i,n) in projected:
                    p.q[n]=saved[i][n]
                else:
                    p.q[n]=saved[i][n].slerp(p.q[n],.30)
                p.cache.clear()
    def write(use_trial):
        prev = dict(anchors)
        for i,p in enumerate(poses):
            for n in changed:
                write_rotation(r.obj.pose.bones[n],p.q[n] if use_trial else saved[i][n],first+i,prev)
    write(True)
    trial = inspect_candidate()
    comparison = outcomes(before,trial)
    keep = (not comparison["new_continuity_findings"] and not comparison["intent_regressions"] and not comparison["lost_coverage"]
            and not comparison["new_errors"] and len(trial["issues"]) < len(after["issues"]))
    if not keep:
        write(False)
    return (trial if keep else after), {"frames": sorted(rows), "used": keep,"bones":sorted(changed),
                                        "new_continuity_findings":comparison["new_continuity_findings"]}


def fit_wrist_to_skin(r,poses,changed,report,metadata,inspect_candidate):
    """Reduce a repaired wrist's excursion only if its weighted mesh improves."""
    weights={}
    first=report["frames"][0]
    for side in SIDES:
        name=r.names.get("hand."+side)
        if name not in changed: continue
        bone=r.obj.data.bones[name]
        groups={name,*(b.name for b in bone.children_recursive)}
        for row in report["issues"]:
            if row["code"]!="mesh_strain": continue
            obj=bpy.context.scene.objects[row["role"]]
            influenced=any(sum(g.weight for g in obj.data.vertices[v].groups
                               if obj.vertex_groups[g.group].name in groups)>.4 for v in row["vertices"])
            if not influenced: continue
            for j,w in ((-2,.25),(-1,.75),(0,1),(1,.75),(2,.25)):
                i=round(row["frame"])-first+j
                if 0<i<len(poses)-1 and not metadata.get(str(first+i),{}).get("targets",{}).get(side):
                    weights[name,i]=max(w,weights.get((name,i),0))
    if not weights: return report,{}
    names=sorted({name for name,_ in weights})
    def apply_gain(gain):
        prev={}
        for i,p in enumerate(poses):
            for n in names:
                amount=weights.get((n,i),0)*(1-gain)
                write_rotation(r.obj.pose.bones[n],p.q[n].slerp(IDENTITY,amount) if amount else p.q[n],first+i,prev)
    best_gain=1.
    best=report
    for gain in (.9,.8):
        apply_gain(gain)
        trial=inspect_candidate()
        diff=outcomes(best,trial)
        if (diff["introduced"]==0 and diff["resolved"]>0 and
                trial["metrics"]["mesh_strain"]["flagged"]<best["metrics"]["mesh_strain"]["flagged"]):
            best_gain,best=gain,trial
            if not best["metrics"]["mesh_strain"]["flagged"]: break
    if best_gain!=gain: apply_gain(best_gain)
    # Subsequent local continuity trials must start on the accepted skin fit,
    # including intermediate weights, not on the pre-fit rotations.
    if best_gain!=1:
        for (name,i),weight in weights.items():
            p=poses[i]
            p.q[name]=p.q[name].slerp(IDENTITY,weight*(1-best_gain))
            p.cache.clear()
    return best,{"bones":names,"excursion_scale":best_gain}


def fit_wrist_clearance(r,poses,arcs,first,metadata,before,after,inspect_candidate,anchors):
    """Shorten one repaired, neutral-to-neutral bend only on measured evidence.

    Use a single amplitude for the whole gesture. Per-frame clipping can flatten
    the peak, move it in time, or transfer a crossing to a neighbouring frame.
    """
    if len(arcs)!=1 or len(poses)>241:return after,None
    arc=arcs[0]
    role=arc["role"]
    name=r.names[role]
    def hits(report):
        return [x for x in report["issues"] if x["code"]=="lower_surface" and x["role"]==role]
    contacts=hits(after)
    if not contacts:return after,None
    bone=r.obj.pose.bones[name]
    if bone.rotation_mode!="QUATERNION":return after,None
    left,right=arc["first"]-first,arc["last"]-first
    q=[p.q[name].normalized() for p in poses]
    def excursion(i):return min(q[i].angle,2*math.pi-q[i].angle)
    while left>0 and excursion(left-1)<=excursion(left)+1.e-5:left-=1
    while right+1<len(q) and excursion(right+1)<=excursion(right)+1.e-5:right+=1
    if max(excursion(left),excursion(right))>1.e-4:return after,None
    if not any(first+left<=x["frame"]<=first+right for x in contacts):return after,None
    for i in range(left,right+1):
        row=metadata.get(str(first+i),{})
        if any(row.get(k) for k in ("targets","hand_support","planes","trajectory","lap_support","elbow_guides","pause")):
            return after,None
    def write(gain):
        prev=dict(anchors)
        for i,v in enumerate(q):
            key=v.slerp(IDENTITY,1.-gain) if left<i<right else v
            write_rotation(bone,key,first+i,prev)
    best=after
    chosen=1.
    low,high=0.,1.
    trials=[]
    for _ in range(5):
        gain=(low+high)*.5
        write(gain)
        trial=inspect_candidate()
        diff=outcomes(before,trial)
        count=len(hits(trial))
        trials.append(dict(scale=gain,intersections=count,introduced=diff["introduced"]))
        if count:
            high=gain
            continue
        low=gain
        if not (diff["introduced"] or diff["intent_regressions"] or diff["lost_coverage"]):
            chosen,best=gain,trial
    if chosen!=gain:write(chosen)
    if chosen<1:
        for i in range(left+1,right):
            poses[i].q[name]=q[i].slerp(IDENTITY,1.-chosen)
            poses[i].cache.clear()
    return best,dict(role=role,first=first+left,last=first+right,scale=chosen,
                     initial_intersections=len(contacts),trials=trials)


def remove_interval(action,paths,first,last,slot):
    for fc in curves(action,slot):
        if fc.data_path not in paths: continue
        for i in range(len(fc.keyframe_points)-1,-1,-1):
            key = fc.keyframe_points[i]
            if first<=key.co.x<=last: fc.keyframe_points.remove(key,fast=True)
        fc.update()


def extend_contact_repairs(r,poses,worlds,first,metadata,rows,floor_step=ZERO):
    """After detecting a bad explicit plant, solve the entire continuous contact window."""
    for side in SIDES:
        role = "foot."+side
        marker = "toe."+side if "toe."+side in r.names else role
        if marker not in r.names: continue
        begin = None
        for i in range(len(poses)+1):
            active = i<len(poses) and side in metadata.get(str(first+i),{}).get("contacts",[])
            if active and begin is None: begin=i
            if active or begin is None: continue
            group = range(begin,i)
            detected = {j for j in group if any(x["code"]=="foot_slide" and x["role"]==role for x in rows[first+j])}
            if detected:
                anchor = worlds[begin] @ poses[begin].point(marker)
                for j in group:
                    position = worlds[j] @ poses[j].point(marker)
                    goal=anchor+floor_step*(j-begin)
                    if j not in detected and (position-goal).xy.length>1e-6:
                        rows[first+j].append({"code":"foot_slide","role":role,"anchor":list(goal),"landmark":marker})
            begin=None


def sample_wrist_guards(r, sides, first, last):
    """Half-frame samples catch interpolation drift, including the two range boundaries."""
    scene = bpy.context.scene
    rows = []
    for half in range(2*first-2, 2*last+3):
        frame, part = divmod(half, 2)
        scene.frame_set(frame, subframe=part*.5)
        ob = r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for side in sides:
            bones = [ob.pose.bones[r.names[role]] for role in arm_roles(side)]
            matrices = [ob.matrix_world @ b.matrix for b in bones]
            scale = sum((a.translation-b.translation).length for a,b in zip(matrices,matrices[1:]))
            rows.append((matrices[-1].translation, matrices[-1].to_quaternion(), max(scale,1e-8)))
    return rows


def compare_wrist_guards(a, b):
    angle = distance = 0.0
    for (point,q,length),(other,r,_) in zip(a,b):
        distance = max(distance, (other-point).length/length)
        delta = q.rotation_difference(r)
        angle = max(angle, math.degrees(2*math.atan2(math.hypot(delta.x,delta.y,delta.z),abs(delta.w))))
    return {"samples":len(a), "max_position_arm_lengths":distance, "max_orientation_deg":angle,
            "within_tolerance":bool(a) and distance<=.001 and angle<=.5}


def worsened_findings(before, after):
    original = {(x["frame"],x["role"],x["code"],x["component"],x.get("object","")):x["value"] for x in before["issues"]}
    deteriorated = []
    for x in after["issues"]:
        key = x["frame"],x["role"],x["code"],x["component"],x.get("object","")
        if x["code"]!="elbow_guide" and key in original and x["value"]>original[key]+1e-4:
            deteriorated.append({"frame":x["frame"],"role":x["role"],"code":x["code"],"component":x["component"],
                                 "before":original[key],"candidate":x["value"],"unit":x["unit"]})
    return deteriorated


def protected_samples(r, roles, first, last, times=()):
    if not roles:return {}
    r.require(roles)
    scene=bpy.context.scene
    samples={}
    ticks={tick*.5 for tick in range(2*first,2*last+1)}
    ticks.update(times)
    for tick in sorted(ticks):
        scene.frame_set(math.floor(tick),subframe=tick-math.floor(tick))
        ob=r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for role in roles:
            m=ob.matrix_world @ ob.pose.bones[r.names[role]].matrix
            samples[tick,role]=(m.translation.copy()*scene.unit_settings.scale_length,m.to_quaternion())
    return samples


def protect_delta(start,end):
    mm=deg=0.
    for key,(pos,rot) in start.items():
        p,q=end[key]
        mm=max(mm,(pos-p).length*1000)
        deg=max(deg,math.degrees(2*math.acos(clamp(abs(rot.dot(q)),0.,1.))))
    return {"samples":len(start),"max_mm":mm,"max_deg":deg,"preserved":mm<=1. and deg<=1.}


class StrainCheck:
    """Compare every flagged edge, including non-peak edges on an already flagged mesh."""
    def __init__(self):
        self.baseline={}

    def remember(self,f,name,values,limit,lengths,points,edges):
        import numpy as np
        idx=np.flatnonzero(values>limit+1e-5)
        if idx.size:
            self.baseline[f,name]=(idx,values[idx],lengths[idx])

    def compare(self,f,name,values,limit,lengths,points,edges):
        import numpy as np
        idx=np.flatnonzero(values>limit+1e-5)
        if not idx.size:return
        old_ids,old,dist=self.baseline.get((f,name),(np.array([],dtype=int),np.array([]),np.array([])))
        shared,cur,ref=np.intersect1d(idx,old_ids,assume_unique=True,return_indices=True)
        self.new+=int(len(idx)-len(shared))
        if not len(shared):return
        # Endpoints and subtraction use Blender's single precision coordinates.
        # Discount only sub-resolution length differences on already flagged edges.
        scale=np.max(np.abs(points[edges[shared]]),axis=(1,2))
        noise=4*np.finfo(np.float32).eps*scale
        delta=np.abs(lengths[shared]-dist[ref])
        worse=values[shared]>old[ref]
        self.worse+=int(np.count_nonzero(worse & (delta>noise)))
        self.tiny+=int(np.count_nonzero(worse & (delta<=noise)))

    def check(self,run):
        self.new=self.worse=self.tiny=0
        report=run(self.compare)
        report["edge_comparison"]=dict(new=self.new,worsened=self.worse,subprecision=self.tiny,epsilon_factor=4)
        return report


def repair(r, constraints=None, style=1, meshes=True, *, only_elbows=False,
           only_wrist=None, record_source=None):
    ensure_writable(r)
    scene = bpy.context.scene
    ad = r.obj.animation_data
    if not ad or not ad.action: raise ValueError("補正するアクティブActionがありません")
    original = ad.action
    wrist = "hand."+only_wrist if only_wrist else None
    if wrist:
        if only_elbows or only_wrist not in SIDES or not meshes:
            raise ValueError("手首の単独補正には左右の指定とメッシュ検査が必要です")
        r.require([wrist, *[part+"1."+only_wrist for part in ("index","middle","pinky")]])
        if wrist in (constraints or {}).get("protect",[]):
            raise ValueError("保護する手首は補正できません")
        if scene.frame_start>original.frame_range[0] or scene.frame_end<original.frame_range[1]:
            raise ValueError("手首の単独補正では再生範囲に元のAction全体を含めてください")
    slot_id = ad.action_slot.identifier if ad.action_slot else None
    frame_meta = dict(action_meta(r).get("frames",{}))
    for key,val in (constraints or {}).get("frames",{}).items():
        frame_meta[key] = {**frame_meta.get(key,{}),**val}
    first,last = scene.frame_start,scene.frame_end
    if not 0<=last-first<=24000: raise ValueError("フレーム範囲を確認してください（最大24001フレーム）")
    guided_sides = sorted({s for frame in range(first,last+1) for s in frame_meta.get(str(frame),{}).get("elbow_guides",{})
                           if all(role in r.names for role in arm_roles(s))})
    if only_elbows and not guided_sides:
        raise ValueError("対象区間に、対応済みの腕の肘ガイドを指定してください")
    import take_state
    prior_state=take_state.capture(r)
    original_frame = scene.frame_current
    original_subframe = scene.frame_subframe
    guards = sample_wrist_guards(r,guided_sides,first,last) if only_elbows else None
    scene.frame_set(first)
    rotation_anchors = {pb.name:pb.rotation_quaternion.copy() for pb in r.obj.pose.bones
                        if pb.rotation_mode=="QUATERNION"}
    common_times=[]
    # External performances have no authored intent record. Preserve unverified
    # contact, compare the same instants and guard individual mesh edges.
    external=not (r.obj.get("hm_bundled_actor") or r.obj.get("hm_sample") or action_meta(r).get("sequence"))
    edges=StrainCheck() if wrist or (external and meshes) else None
    before = inspect(r,constraints=constraints,style=style,meshes=meshes,comparison_times=common_times,
                     strain_check=edges.remember if edges else None)
    if record_source:
        record_source(before)
    protected=(constraints or {}).get("protect",[])
    anchors=protected_samples(r,protected,first,last,common_times)
    if not before["issues"]:
        scene.frame_set(original_frame,subframe=original_subframe)
        return {"original_action":original.name,"candidate_action":None,"active_action":original.name,
                "original_slot":slot_id,"accepted":False,
                "status":"unverified" if before["coverage"]["missing"] else "already_clear",
                "changed_bones":[],"wrist_skin_fit":{},"leg_continuity_retry":None,"wrist_continuity_retry":None,
                "wrist_excursions":[],
                "comparison":outcomes(before,before),"elbow_wrist_guard":None,"elbow_unresolved":[],"before":before,"after":before}
    rows = defaultdict(list)
    withheld=Counter()
    advisory={role+"."+s for s,hand in before["coverage"]["hands"].items() if hand["reference"]=="ring1"
              for role in ("hand",*[d+str(n) for d in DIGITS for n in (1,2,3)])}
    for x in before["issues"]:
        role=x["role"]
        if external:
            # Never plant feet or recenter the hips merely because a marker is
            # close to the bind height. A running-in-place clip may be airborne.
            specified="contacts" in frame_meta.get(str(x["frame"]),{})
            if ((x["code"] in ("balance","foot_slide","ground") and not specified)
                    or (x["code"] in ("sole_gap","sole_depth","ground") and "floor_z" not in (constraints or {}))):
                withheld[x["code"]]+=1
                continue
        if role in advisory:
            withheld["alternate_palm"]+=1
            continue
        # Validate the evaluated interpolation, only directly edit whole-frame keys.
        if wrist and (x["role"]!=wrist or x["code"] not in ("rom","wrist_coupling")):
            continue
        if isinstance(x["frame"],int):rows[x["frame"]].append(x)
    poses,worlds = [],[]
    for f in range(first,last+1):
        scene.frame_set(f)
        ob = r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        poses.append(evaluated_pose(r,ob))
        worlds.append(ob.matrix_world.copy())
    if not (only_elbows or wrist):
        speed=(constraints or {}).get("floor_velocity_m_s",[0.,0.])
        floor_step=Vector((*speed,0.))/(scene.unit_settings.scale_length*before["fps"])
        extend_contact_repairs(r,poses,worlds,first,frame_meta,rows,floor_step)
    original_q = [dict(p.q) for p in poses]
    original_l = [{n:v.copy() for n,v in p.loc.items()} for p in poses]
    arcs=[] if only_elbows else shape_wrist_excursions(r,poses,rows,first,frame_meta,style)
    if not only_elbows and meshes and not arcs and not action_meta(r):
        arcs=single_wrist_bend(r,poses,first,before,constraints or {},frame_meta,style)
    if wrist and (not arcs or any(arc["role"]!=wrist for arc in arcs)):
        # Never fall back to solving the entire body or clipping isolated keys.
        scene.frame_set(original_frame,subframe=original_subframe)
        return dict(original_action=original.name,original_slot=slot_id,active_action=original.name,
                    candidate_action=None,changed_bones=[],accepted=False,status="retained_original",
                    reason="指定した手首に単独で補正できる曲げ戻しがありません",
                    comparison=outcomes(before,before),before=before,after=before)
    single=bool(arcs and arcs[0].get("flexion_only"))
    changed,locations = set(),set()
    elbow_unresolved = []
    for i,p in enumerate(poses):
        issues = rows[first+i]
        if not (only_elbows or wrist) and (constraints or {}).get("loop") and last>first:
            tail=max(2,min(round(before["fps"]*.2),last-first))
            blend=max(0,(i-(last-first-tail))/tail)
            for issue in rows[last]:
                if issue["code"]=="loop_pose" and blend:
                    n=r.names[issue["role"]]
                    p.q[n]=p.q[n].slerp(original_q[0][n],blend)
                    p.cache.clear()
        if not (only_elbows or wrist) and i and i+1<len(poses):
            for name in r.names.values():
                a,b,c = (row[name] for row in original_q[i-1:i+2])
                def gap(x,y): return 2*math.degrees(math.acos(clamp(abs(x.dot(y)),-1,1)))
                if min(gap(a,b),gap(b,c))>max(14,600/before["fps"]) and gap(a,c)<.55*min(gap(a,b),gap(b,c)):
                    p.q[name] = a.slerp(c,.5)
                    p.cache.clear()
        meta = frame_meta.get(str(first+i),{})
        if not (only_elbows or wrist):
            if not single:
                correct_frame(p,issues,worlds[i],meta,style,(constraints or {}).get("floor_z",0))
        for issue in issues:
            if issue["code"] == "elbow_guide":
                side = issue["role"][-1]
                unresolved = fit_guide(p,side,meta["elbow_guides"][side],worlds[i])
                if unresolved: elbow_unresolved.append({"frame":first+i,"side":side,"reason":unresolved})
        changed.update(n for n,q in p.q.items() if abs(q.normalized().dot(original_q[i][n].normalized()))<.9999998)
        locations.update(n for n,v in p.loc.items() if (v-original_l[i][n]).length>1e-6)
    if wrist and (changed-{r.names[wrist]} or locations):
        raise ValueError("指定した手首以外の変更を検出しました")
    if not (only_elbows or wrist):
        changed.update(smooth_flagged_rotations(r,poses,rows,first,frame_meta))
    original.use_fake_user = True
    candidate = original.copy()
    candidate.name = original.name+" · Corrected"
    candidate.use_fake_user = True
    candidate["hm_original_action"] = original.name
    take_state.remember(candidate,prior_state)
    if slot_id: candidate["hm_original_slot"] = slot_id
    ad.action = candidate
    if slot_id:
        ad.action_slot = next(s for s in candidate.slots if s.identifier==slot_id)
    slot = ad.action_slot
    paths = set()
    for n in changed:
        bone = r.obj.pose.bones[n]
        mode = bone.rotation_mode
        prop = "rotation_quaternion" if mode=="QUATERNION" else "rotation_axis_angle" if mode=="AXIS_ANGLE" else "rotation_euler"
        paths.add(bone.path_from_id(prop))
    paths.update(r.obj.pose.bones[n].path_from_id("location") for n in locations)
    remove_interval(candidate,paths,first,last,slot)
    # Matrix decomposition may return -q on a clip whose saved quaternion is q.
    # Anchor to the existing curve sign to avoid a flip against an adjacent untouched key.
    prev = dict(rotation_anchors)
    for i,p in enumerate(poses):
        for n in changed: write_rotation(r.obj.pose.bones[n],p.q[n],first+i,prev)
        for n in locations:
            pb = r.obj.pose.bones[n]
            pb.location = p.loc[n]
            pb.keyframe_insert(data_path="location",frame=first+i,group=n)
    linearize(candidate,paths,(first,last),slot)
    from surface import reference_modifiers,correct_reference_surface
    saved_modifiers={m.name:(m.show_viewport,m.show_render) for m in reference_modifiers(r)}
    surface_ok = True
    if not wrist and meshes and (r.obj.get("hm_sample") or r.obj.get("hm_bundled_actor") or r.obj.get("hm_fit_skin")) and (paths or not only_elbows and before["metrics"]["mesh_strain"]["flagged"]):
        # The reference skin has pose-specific offsets. A candidate needs its own
        # table for the whole take, including existing offsets outside the edit interval.
        surface_span = ((min(first,math.floor(original.frame_range[0])),max(last,math.ceil(original.frame_range[1])))
                        if only_elbows else (first,last))
        surface = (correct_reference_surface(r,candidate,surface_span,frames=frame_meta,floor_z=(constraints or {}).get("floor_z"))
                   if surface_span[1]-surface_span[0]<=24000
                   else {"status":"corrective_table_budget"})
        surface_ok = bool(surface and surface.get("status") in ("applied","already_clear"))
        if surface:
            meta=action_meta(r)
            meta["reference_surface"]=surface
            candidate["hm_metadata"]=json.dumps(meta,ensure_ascii=False,separators=(",",":"))
            candidate["hm_original_surface_flags"]=json.dumps(saved_modifiers)
    def inspect_candidate():
        def run(check):
            return inspect(r,constraints=constraints,style=style,meshes=meshes,
                           comparison_times=common_times,strain_check=check)
        return edges.check(run) if edges else run(None)
    after=inspect_candidate()
    wrist_skin={}
    if not only_elbows and meshes and not r.obj.get("hm_sample") and after["metrics"]["mesh_strain"]["flagged"]:
        after,wrist_skin=fit_wrist_to_skin(r,poses,changed,after,frame_meta,inspect_candidate)
    if meshes and arcs and not single and not action_meta(r).get("reference_surface") and not (constraints or {}).get("offer_holds"):
        after,clearance=fit_wrist_clearance(r,poses,arcs,first,frame_meta,before,after,inspect_candidate,rotation_anchors)
        if clearance:wrist_skin["clearance"]=clearance
    retry=None
    eligible=set()
    if before["metrics"]["leg_posture"]["flagged"]:
        eligible.update(n for k,n in r.names.items() if k.startswith(("shin.","thigh.")))
    wrists={n for k,n in r.names.items() if k.startswith("hand.")}
    if not only_elbows:
        eligible.update(wrists)
    if eligible & changed:
        after,retry=retry_continuity(r,poses,first,frame_meta,eligible & changed,before,after,inspect_candidate,rotation_anchors)
    # A rejected fit can write its former best a second time. Inspect the
    # actual final curves, not a stale report from an earlier trial.
    smooth=[]
    if external and paths:
        import transition_check
        smooth=transition_check.preserve_smooth_keys(original,candidate,slot_id,paths,first,last)
    if wrist_skin or retry or smooth:after=inspect_candidate()
    outcome = outcomes(before,after)
    if smooth:outcome["preserved_bezier_paths"]=smooth
    outcome["protected"]=protect_delta(anchors,protected_samples(r,protected,first,last,common_times))
    # Keep both comparisons. A candidate that creates new errors or increases findings stays inactive.
    accepted = (outcome["protected"]["preserved"] and not outcome["lost_coverage"]
                and outcome["new_errors"] == 0 and outcome["intent_regressions"] == 0
                and outcome["new_continuity_findings"] == 0 and outcome["after_findings"] < outcome["before_findings"])
    if withheld:outcome["inspection_only"]=dict(withheld)
    if external and not wrist:
        outcome["worsened"]=[x for x in worsened_findings(before,after) if x["code"]!="mesh_strain"]
        if edges:
            outcome["mesh_edges"]=after["edge_comparison"]
            accepted=(accepted and not outcome["mesh_edges"]["new"] and not outcome["mesh_edges"]["worsened"]
                      and not before["coverage"]["missing"] and not after["coverage"]["missing"])
        accepted=(accepted and not outcome["introduced"] and not outcome["worsened"]
                  and before["coverage"]["sample_count"]==after["coverage"]["sample_count"])
    if wrist:
        count = lambda report: sum(x["role"]==wrist and x["code"] in ("rom","wrist_coupling")
                                   for x in report["issues"])
        outcome["wrist"] = {"role":wrist,"before":count(before),"after":count(after)}
        outcome["worsened"] = [x for x in worsened_findings(before,after) if x["code"]!="mesh_strain"]
        outcome["mesh_edges"] = after["edge_comparison"]
        accepted = (accepted and count(after)<count(before) and not outcome["introduced"]
                    and not outcome["worsened"] and not before["coverage"]["missing"]
                    and not outcome["mesh_edges"]["new"] and not outcome["mesh_edges"]["worsened"]
                    and not after["coverage"]["missing"]
                    and before["coverage"]["sample_count"]==after["coverage"]["sample_count"])
    if single:
        # Preserve the original on any residual crossing, unknown or new fault.
        accepted=accepted and not after["coverage"]["missing"] and not after["issues"]
    if action_meta(r).get("recipe") or any(item.get("hand_support") or item.get("planes") for item in frame_meta.values()):
        guard=("hand_fold","digit_surface","pinch_surface","pinch_cross","fist_gap","support_gap","pinch_gap","box_palm","box_thumb","box_fingers","box_thumb_top","box_arm","prop_surface","grasp_clearance","cup_digit","trajectory","surface_distance","surface_drift","hand_support_height","hand_support_drift","foot_slide","palm","finger")
        if "sole_patch" in before["metrics"]:guard+=("sole_patch",)
        if "wrist_stall" in before["metrics"]:guard+=("wrist_stall",)
        for key in ("finger_opening","digit_gain"):
            if key in before["metrics"]:guard+=(key,)
        outcome["lost_targets"]=[k for k in guard if k not in after["metrics"] or after["metrics"][k]["observations"]<before["metrics"][k]["observations"]
            or (after["metrics"][k]["max"] or 0)>(before["metrics"][k]["max"] or 0)+(1 if k in ("palm","finger") else .001)]
        accepted=accepted and not outcome["lost_targets"] and not after["coverage"]["missing"]
    wrist_guard = None
    if only_elbows:
        wrist_guard = compare_wrist_guards(guards,sample_wrist_guards(r,guided_sides,first,last))
        old, new = (x["metrics"]["elbow_guide"] for x in (before,after))
        compared = [{(v["frame"],v["side"]) for v in report["elbow_guide_readings"] if v["signed_error_deg"] is not None}
                    for report in (before,after)]
        outcome["worsened_other_findings"] = worsened_findings(before,after)
        accepted = (accepted and surface_ok and wrist_guard["within_tolerance"] and compared[0]==compared[1]
                    and new["flagged"]<old["flagged"] and outcome["introduced"]==0 and not outcome["worsened_other_findings"])
    def dense_check(candidate,outcome,step=None,extra=None):
        if last<=first:return True
        if extra is None:
            import transition_check
            edited={r.names[step["role"]]} if step else changed
            focus=transition_check.samples(r.obj,original,slot_id,edited,first,last,before["fps"])
            if before["coverage"]["minimum_hz"]>=120 and not focus:return True
        # A newly keyed joint can change speed or lose contact only between
        # source frames. Inspect the final curves against the same dense source.
        settings={**(constraints or {}),"sample_hz":max(120,(constraints or {}).get("sample_hz",0))}
        times=list(common_times)
        if extra:times.extend(extra)
        fine=StrainCheck() if meshes else None
        def measure(check):
            return inspect(r,constraints=settings,style=style,meshes=meshes,
                           comparison_times=times,strain_check=check)
        take_state.restore(r)
        dense_before=measure(fine.remember if fine else None)
        # Include the supplemental grid in the protected-bone comparison.
        div=round(dense_before["coverage"]["minimum_hz"]/dense_before["fps"])
        times.extend(i/div for i in range(first*div,last*div+1))
        guard=protected_samples(r,protected,first,last,times)
        ad.action=candidate
        if slot_id:ad.action_slot=next(s for s in candidate.slots if s.identifier==slot_id)
        dense_after=fine.check(measure) if fine else measure(None)
        diff=outcomes(dense_before,dense_after)
        diff["minimum_hz"]=dense_before["coverage"]["minimum_hz"]
        diff["samples"]=dense_before["coverage"]["sample_count"]
        diff["protected"]=protect_delta(guard,protected_samples(r,protected,first,last,times))
        diff["mesh_edges"]=dense_after.get("edge_comparison")
        diff["worsened"]=[x for x in worsened_findings(dense_before,dense_after) if x["code"]!="mesh_strain"]
        keys={(x["frame"],x["code"],x["role"],x["component"]) for x in dense_before["issues"]}
        diff["new_examples"]=[{k:x[k] for k in ("frame","code","role","component","value","threshold","unit")}
             for x in dense_after["issues"] if (x["frame"],x["code"],x["role"],x["component"]) not in keys][:10]
        accepted=(not diff["introduced"] and not diff["worsened"] and not diff["lost_coverage"]
                  and diff["protected"]["preserved"] and not diff["intent_regressions"]
                  and diff["after_findings"]<diff["before_findings"]
                  and diff["samples"]==dense_after["coverage"]["sample_count"]
                  and (fine is None or not (fine.new or fine.worse or dense_before["coverage"]["missing"]
                                           or dense_after["coverage"]["missing"])))
        if step and step["target"]=="ankle_flexion":
            diff["sole_preserved"]=local_repair.foot_guard(dense_before,dense_after,step)
            accepted=accepted and diff["sole_preserved"]
        diff["passed"]=bool(accepted)
        if extra is not None:
            diff["refinement"]=16
            outcome["transitions"]=diff
        else:
            outcome["subframes"]=diff
            if accepted and focus:
                accepted=dense_check(candidate,diff,step,focus)
                diff["passed"]=bool(accepted)
        return accepted
    if accepted and external:accepted=dense_check(candidate,outcome)
    if not accepted:
        if external:take_state.restore(r)
        else:
            ad.action = original
            if slot_id: ad.action_slot=next(s for s in original.slots if s.identifier==slot_id)
        for m in reference_modifiers(r):
            m.show_viewport,m.show_render=saved_modifiers.get(m.name,(False,False))
        if external and meshes and not (only_elbows or wrist or single):
            import local_repair
            local=local_repair.retry(r,original,prior_state,before,outcome,edges,style,constraints,common_times,dense_check)
            if local:
                discarded=candidate
                candidate,after,outcome,name=local
                accepted=True
                changed,locations={name},set()
                wrist_skin,retry,arcs={},None,[]
                if discarded.users<=int(discarded.use_fake_user):bpy.data.actions.remove(discarded)
    scene.frame_set(original_frame,subframe=original_subframe)
    return {"original_action":original.name,"candidate_action":candidate.name,"active_action":ad.action.name,
            "original_slot":slot_id,"accepted":accepted,
            "status":"improved" if accepted else "already_clear" if not before["issues"] else "retained_original",
            "changed_bones":sorted(changed|locations),"wrist_skin_fit":wrist_skin,
            "leg_continuity_retry":retry if retry and set(retry["bones"])-wrists else None,
            "wrist_continuity_retry":retry if retry and wrists.intersection(retry["bones"]) else None,
            "wrist_excursions":arcs,
            "comparison":outcome,"elbow_wrist_guard":wrist_guard,"elbow_unresolved":elbow_unresolved,"before":before,"after":after}
