"""Alternative upper-arm placement for new, free-arm gestures. No rest edits."""
import math
import numpy as np

SIDES = ("L","R")


def _contour_markers(r,objects):
    """Resolve the read-only anchors in our own lateral deformation graph.
    A hidden empty or a matching object name alone is not evidence."""
    from flank import FIELD,PATCH,MODIFIER
    markers=set()
    for mesh in objects:
        if mesh.type!="MESH" or mesh.find_armature()!=r.obj:continue
        mod=mesh.modifiers.get(MODIFIER)
        if not mod or mod.type!="NODES" or not mod.node_group:continue
        if (not mod.node_group.name.startswith(MODIFIER) or not mod.show_viewport or
                not mod.show_render or FIELD not in mesh.data.attributes or PATCH not in mesh.data.attributes):
            continue
        for node in mod.node_group.nodes:
            if node.bl_idname!="GeometryNodeObjectInfo" or node.mute:continue
            pin=node.inputs.get("Object")
            if not pin or pin.is_linked or not any(o.is_linked for o in node.outputs):continue
            ob=pin.default_value
            if (ob and ob.type=="EMPTY" and ob.hide_render and ob.hide_select and
                    ob.instance_type=="NONE" and not ob.animation_data and not ob.constraints
                    and not ob.children and ob.parent==r.obj and ob.parent_type=="BONE"
                    and ob.parent_bone in {r.names.get("forearm."+s) for s in SIDES}):
                markers.add(ob)
    return markers


def hand_attachments(r, objects):
    """Do not infer whether the author meant to use a bone-parented item."""
    if not all("upper_arm."+s in r.names for s in SIDES):return []
    owners={}
    for side in SIDES:
        root=r.obj.pose.bones[r.names["upper_arm."+side]]
        owners.update({b.name:side for b in (root,*root.children_recursive)})
    result=[]
    for ob in objects:
        if (ob.parent == r.obj and ob.parent_type == "BONE" and ob.parent_bone in owners
                and not (ob.hide_render and ob.hide_viewport and not ob.animation_data and not ob.children)):
            result.append(dict(side=owners[ob.parent_bone],bone=ob.parent_bone,name=ob.name))
    if result and r.obj.get("hm_auto_rig"):
        markers={ob.name for ob in _contour_markers(r,objects)}
        result=[row for row in result if row["name"] not in markers]
    return sorted(result,key=lambda v:(v["side"],v["name"]))


def shift_landmarks(start,middle,side):
    """Pelvic translation relative to the ankles. Never a COM or load proxy."""
    values=[]
    for hip,left,right in (start,middle):
        axis=left-right
        axis.z=0.
        if axis.length < 1.e-7:return {"samples":0}
        values.append((hip-(left+right)*.5).dot(axis.normalized()))
    return dict(samples=1,frame="ankle_midpoint",pelvis_toward_mm=round(
        (values[1]-values[0])*(1000 if side=="L" else -1000),5),
        ankle_travel_mm={s:round((middle[i]-start[i]).length*1000,5)
                         for i,s in enumerate(SIDES,1)})


def path_change(before,after,profile,settings):
    if not before or [t[0] for t in before] != [t[0] for t in after]:
        return {"accepted":False,"reason":"時点が一致しません"}
    a,b=[np.array([row[1] for row in path],dtype=float) for path in (before,after)]
    angle=max(math.degrees(q.rotation_difference(v).to_exponential_map().length)
              for x,y in zip(before,after) for q,v in zip(x[2],y[2]))
    diff=b-a
    peak=np.linalg.norm(diff,axis=-1).max(axis=0)
    trajectory=np.linalg.norm(diff-diff[0],axis=-1).max(axis=0)
    length=min(profile["sides"][s]["arm_m"] for s in SIDES)
    relative=[p[:,[3,6]]-p[:,0:1] for p in (a,b)]
    paths=[np.linalg.norm(np.diff(p,axis=0),axis=-1).sum(axis=0) for p in relative]
    # Engineering limits for comparing two generated takes, not human ROM.
    pure=not any(settings.get(k) for k in ("socket","cap","shoulder_yaw","shoulder_drop",
                                           "outward","follow_swing")) and settings["extension"]==.996
    scale=.00025 if pure else (.30 if settings.get("socket") else .18)*length
    path_limit=.00025 if pure else .10*length
    ok=(np.isfinite(diff).all() and max(peak)<=scale and max(trajectory)<=path_limit
        and angle<=(.25 if pure else 25.) and (paths[1]+.01*length>=.90*paths[0]).all())
    if settings.get("socket"):
        # Shoulder translation alone used to stack with lateral rotations at
        # both joints. Limit absolute wrist drift as well as the relative path.
        ok=ok and max(peak[3],peak[6])<=.195*length and max(peak[2],peak[5])<=.22*length
    if settings.get("cap"):
        ok=ok and max(peak)<=.105*length and max(trajectory)<=.065*length
    return dict(accepted=bool(ok),samples=len(a),roll_only=pure,
                position_mm=(peak*1000).tolist(),path_mm=(trajectory*1000).tolist(),
                rotation_deg=angle,wrist_travel_m=[p.tolist() for p in paths])


def modular_arms(r, profile, objects, held=None):
    """Only independently skinned, movable pieces attached to the chest.

    A sleeve on a continuous body, any unknown attachment or a location
    channel in use makes this ineligible. Do not guess from bone names.
    """
    if (not profile["ready"] or profile["policy"]["type"] != "stylized"
            or "chest" not in r.names or any("clavicle."+s in r.names for s in SIDES)):
        return False
    armature = r.obj
    attached=hand_attachments(r,objects)
    if attached or held:
        from held_items import binding
        if not binding(r,objects,attached,held)["active"]:return False
    chains = {}
    core = {}
    for s in SIDES:
        arm, elbow, wrist = (armature.pose.bones[r.names[k+"."+s]]
                             for k in ("upper_arm","forearm","hand"))
        if (not arm.parent or arm.parent.name != r.names["chest"]
                or elbow.parent != arm or wrist.parent != elbow
                or arm.bone.use_connect or not arm.bone.use_local_location
                or any(arm.lock_location) or arm.location.length > 1.e-7
                or arm.constraints or arm.bone.inherit_scale != "FULL"):
            return False
        core[s] = {arm.name, elbow.name, wrist.name}
        # A hand may have unkeyed descendants (fingers, socket markers).
        # They follow their existing parent; never write to them.
        chains[s] = core[s] | {b.name for b in wrist.children_recursive}
        if any(b.name not in chains[s] for b in arm.children_recursive):
            return False
    if any(b.constraints or any(abs(x-1)>1.e-5 for x in b.scale)
           for b in armature.pose.bones):
        return False
    if armature.animation_data and armature.animation_data.drivers:
        return False
    pieces = {s:0 for s in SIDES}
    for ob in objects:
        if ob.parent == armature and ob.parent_type == "BONE":
            if (ob.type!="MESH" or ob.constraints or ob.animation_data or ob.modifiers
                    or ob.children or ob.data.shape_keys or ob.instance_type!="NONE"):
                return False
        if ob.type != "MESH" or ob.find_armature() != armature:
            continue
        groups = {g.index:g.name for g in ob.vertex_groups}
        touched = {groups[g.group] for v in ob.data.vertices for g in v.groups if g.weight > 0}
        for side, chain in chains.items():
            if not touched & chain:
                continue
            if (not core[side] <= touched <= chain or ob.hide_render or ob.data.shape_keys
                    or any(not any(g.weight > 0 for g in v.groups) for v in ob.data.vertices)
                    or len(ob.modifiers) != 1 or ob.modifiers[0].type != "ARMATURE"
                    or ob.modifiers[0].object!=armature or not ob.modifiers[0].show_viewport
                    or not ob.modifiers[0].show_render or ob.hide_viewport):
                return False
            pieces[side] += 1
    return all(pieces[s] == 1 for s in SIDES)


def separate_head(r,objects):
    """Only a single independently weighted, movable head on the chest."""
    if "neck" in r.names or not all(k in r.names for k in ("head","chest")):return False
    bone=r.obj.pose.bones[r.names["head"]]
    if (not bone.parent or bone.parent.name!=r.names["chest"] or bone.bone.use_connect
            or not bone.bone.use_local_location or bone.bone.inherit_scale!="FULL"
            or bone.constraints or any(bone.lock_location) or bone.location.length>1.e-7):
        return False
    found=0
    for ob in objects:
        if ob.type!="MESH" or ob.find_armature()!=r.obj:continue
        group=ob.vertex_groups.get(bone.name)
        if not group:continue
        weighted=[v for v in ob.data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)]
        if not weighted:continue
        if (len(weighted)!=len(ob.data.vertices) or ob.hide_render or ob.hide_viewport
                or ob.data.shape_keys or len(ob.modifiers)!=1 or ob.modifiers[0].type!="ARMATURE"
                or ob.modifiers[0].object!=r.obj or not ob.modifiers[0].show_viewport
                or not ob.modifiers[0].show_render or not len(ob.data.polygons)
                or any(g.group!=group.index and g.weight>0 for v in weighted for g in v.groups)):
            return False
        found+=1
    return found==1


def support_tilt(p,gesture,settings,scale):
    """Roll a rigid head on a short torso. Retain the authored head rotation."""
    from rig import rotate
    r=p.rig
    share,upper,lower,rise=settings
    angle=-gesture.sign*gesture.data["tilt"]*gesture.head*share
    saved={k:p.delta(k) for k in ("spine","chest","head") if k in r.names}
    for bone,weight in (("spine",.43),("chest",1.)):
        if bone in saved:p.set_delta(bone,rotate(r.front,angle*weight)@saved[bone])
    p.set_delta("head",saved["head"])
    key=r.names["head"]
    p.loc[key]=r.rot[key].inverted()@(r.up*(rise*gesture.head/scale))
    p.cache.clear()
    return rotate(r.front,angle*upper),rotate(r.front,angle*lower)


def bilateral_compression(r,report,objects,links):
    """Check both sides of a weighted joint, not just a mesh or bone name."""
    found=set()
    for row in report["issues"]:
        if row["code"]!="mesh_strain" or row.get("length_ratio",1.)>=1.:continue
        mesh=objects.get(row["role"])
        if not mesh or mesh.type!="MESH" or mesh.find_armature()!=r.obj:continue
        groups={mesh.vertex_groups[g.group].name for i in row.get("vertices",())
                if 0<=i<len(mesh.data.vertices) for g in mesh.data.vertices[i].groups if g.weight>.1}
        for s in SIDES:
            if {r.names.get(k+"."+s) for k in links}<=groups:found.add(s)
        if len(found)==2:return True
    return False


def missing_shift_only(report):
    """An unresolved mass estimate is never a completed weight transfer."""
    shift=report.get("stance_shift") or {}
    coverage=report["coverage"]
    reason=shift.get("unmeasured_reason")
    return bool(reason and coverage["status"]=="incomplete"
                and coverage.get("com",{}).get("usable") is False
                and shift.get("samples")==0 and shift.get("load_measured") is False
                and shift.get("landmarks",{}).get("samples")==1
                and not report.get("hand_attachments")
                and set(coverage["missing"])=={reason,"stance_shift の必要な測定が不足"})


def support_trace(r,trajectory):
    """Keep the non-arm motion fixed when COM cannot be scored."""
    import bpy
    roles=["hips","head"]+[k+"."+s for k in ("thigh","shin","foot") for s in SIDES]
    if not trajectory or not all(k in r.names for k in roles):return None
    bones=[r.obj.pose.bones[r.names[k]] for k in roles]
    scene=bpy.context.scene
    saved=scene.frame_current,scene.frame_subframe
    path=[]
    try:
        for t,*_ in trajectory:
            scene.frame_set(math.floor(t),subframe=t-math.floor(t))
            path.append([tuple(tuple(v) for v in r.obj.matrix_world @ b.matrix) for b in bones])
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    return np.asarray(path)


def isolated_arms(before,after,first,second):
    """Additional vetoes for the intersection-only correction on a new take."""
    if (first is None or second is None or first.shape!=second.shape
            or first.shape!=(before["coverage"]["sample_count"],8,4,4)
            or not np.isfinite(first).all() or not np.array_equal(first,second)
            or not missing_shift_only(after) or after["issues"]
            or before["stance_shift"]!=after["stance_shift"]
            or before["coverage"]["com"]!=after["coverage"]["com"]):
        return False
    shoulders=after.get("shoulder_attachment") or {}
    return set(shoulders)==set(SIDES) and all(
        row["samples"]==len(first) and row["min_pairs"]>0 for row in shoulders.values())


def socket_trials(r, report, objects, motion=None):
    # Paired head/sleeve and forearm/body intersections at the start,
    # not an intentional hand contact or a missing observation.
    needed = {frozenset((zone, limb+"."+s)) for s in SIDES
              for zone,limb in (("head","arm"),("torso","forearm"))}
    hits = {frozenset((x["role"],x["component"])) for x in report.get("intersection_history",[])
            if x["initial_pairs"] and x["measured"] == x["expected"]}
    if not needed.issubset(hits):
        return
    profile = report["body_profile"]
    if not modular_arms(r,profile,objects,report.get("held_items",{}).get("declared")):
        return
    # Length fractions are search bounds for the separated shoulder pieces,
    # not anatomical angles. Their attachment is checked on the evaluated mesh.
    arm = min(profile["sides"][s]["arm_m"] for s in SIDES)
    span = profile["shoulder_span_m"]
    if motion=="squat" and not report.get("hand_attachments") and bilateral_compression(r,report,objects,("thigh","shin")):
        # Move the pelvis back, keeping depth, timing and foot targets.
        # The small lead-in fades as the arms swing up.
        for dx,dz,out,distal,roll,prep in (
                (.173,.003,.015,-.235,-12.,-.8),(.168,.006,.025,-.234,-16.,-1.4)):
            if math.hypot(dx,dz)*arm<=.21*span:
                yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,
                           arm_roll=roll,squat_support=(.129,prep))
    # Elbow clearance and distal direction have different optima. Keep
    # intentional gesture spread on both links. These are dimensionless
    # offsets from the measured base posture, scaled by actual segment length.
    for dx,dz,out,distal,roll in (
            (.128,.008,.215,-.235,0.),(.117,.034,.25,-.225,-20.),
            (.126,.045,.20,-.18,-13.),
            (.118,.036,.215,-.115,-20.),(.128,.036,.17,-.115,-20.),
            (.128,.020,.215,-.105,-12.),(.133,.032,.215,-.085,0.),
            (.132,.115,.28,-.16,-20.),(.140,.108,.22,-.04,-12.),(.135,.115,.30,-.18,-13.),
            (.135,.115,.30,-.10,-13.),(.130,.110,.28,-.01,0.),
            # Broader cuffs: keep the elbows clear while the forearms
            # return towards the waist. Try after the primary set.
            (.126,.012,.28,-.12,0.),(.132,.05,.28,-.10,-20.),
            (.126,.045,.31,-.085,-20.)):
        if math.hypot(dx,dz)*arm <= .21*span:
            yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,arm_roll=roll)
    if motion=="weight" and not report.get("hand_attachments"):
        # A lateral lean brings one sleeve closer to a broad head shell.
        for dx,dz,out,distal,roll in ((.142,.05783,.29257,-.11308,-10.61833),
                                     (.12226,.06170,.3339,-.08529,-16.27168)):
            if math.hypot(dx,dz)*arm<=.21*span:
                yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,arm_roll=roll)
    # A rigid hood or fringe can meet just one sleeve during a gesture.
    # Try these only after every fixed head position has failed.
    clearances={
        "nod":((.126,.045,.31,-.085,-20.,.010,0.,0.),
               (.126,.045,.31,-.085,-20.,.018,0.,0.)),
        "squat":((.132,.050,.28,-.10,-20.,.072,.040,-6.),
                 (.132,.050,.28,-.10,-20.,.080,.020,-6.)),
        "spread":((.132,.050,.28,-.10,-20.,.044,0.,0.),
                  (.132,.050,.28,-.10,-20.,.052,0.,0.)),
    }
    if motion in clearances and not report.get("hand_attachments") and separate_head(r,objects):
        for dx,dz,out,distal,roll,rise,back,pitch in clearances[motion]:
            if math.hypot(dx,dz)*arm<=.21*span:
                yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,
                           arm_roll=roll,head_clearance=(rise*arm,back*arm,pitch))
    declared=report.get("held_items",{}).get("declared",{})
    if len(declared)==1 and any(i["code"]=="held_cross" for i in report["issues"]):
        side=next(iter(declared))
        for dx,dz,out,distal,roll,turn in (
                (.1162,.0304,.2542,.0228,-8.3,(-6.54,-2.35,-12.2)),
                (.1026,.0428,.3713,.0236,.82,(-10.4,-.15,-12.67))):
            if math.hypot(dx,dz)*arm <= .21*span:
                yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,
                           arm_roll=roll,carry_turn=(side,*turn))
    if motion!="tilt" or not separate_head(r,objects) or report.get("hand_attachments"):return
    # Keep the angle of the tilt. Roll part of the way with the chest before
    # lifting a detached, overlapping head shell, with contact at every sample.
    for dx,dz,out,distal,roll,share,upper,lower,rise in (
            (0.11671, 0.07302, 0.42509, -0.10848, 4.53112, 0.11018, 1.6, 0.31918, 0.06312),
            (0.1227, 0.07824, 0.42311, -0.10484, 3.01823, 0.09509, 1.35452, 0.46222, 0.05873),
            (0.10596, 0.06858, 0.44, -0.08465, -8.46242, 0.12094, 1.48718, 0.07455, 0.084),
            (.125,.097,.43,-.067,2.,.065,1.4,.4,.045),
            (.123,.103,.426,-.056,-18.,.07,1.52,.21,.05),
            (.1203,.096,.403,-.04,-6.8,.103,1.56,.125,.072),
            (.1236,.0934,.394,-.051,-12.9,.108,1.58,.09,.072),
            # A higher sleeve with more chest follow can preserve the seam
            # while the hair clears the descending shoulder.
            (.13166,.08840,.38380,-.08089,12.8459,.14760,1.57697,.34098,.084),
            (.131,.099,.387,-.073,12.6,.132,1.56,.35,.081),
            (.132,.0976,.43,-.081,-19.3,.102,1.2,.24,.084),
            (.132,.096,.386,-.074,11.5,.145,1.57,.35,.082)):
        if math.hypot(dx,dz)*arm <= .21*span:
            yield dict(socket=(dx*arm,dz*arm),outward=out,forearm_out=distal,arm_roll=roll,
                       tilt_support=(share,upper,lower,rise*arm))


def roll_trials(r, report, knee, motion=None):
    # Preserve hand and forearm transforms on the first trials. A collar
    # variant can change the wrist location and is restricted to free arms.
    if report.get("hand_attachments"):return
    for s in SIDES:
        arm, fore, hand = (r.obj.pose.bones[r.names[k+"."+s]]
                           for k in ("upper_arm","forearm","hand"))
        if (fore.parent != arm or hand.parent != fore or
                any(b.constraints or any(b.lock_rotation) for b in (arm,fore,hand))):
            return
    extension = .978 if knee else .996
    for angle in (8.,-8.,14.,-14.,20.,-20.):
        yield dict(arm_roll=angle,extension=extension)
    if not all("clavicle."+s in r.names and
               r.obj.pose.bones[r.names["clavicle."+s]] in
               r.obj.pose.bones[r.names["upper_arm."+s]].parent_recursive for s in SIDES):
        return
    for roll,yaw,drop,width,track in ((14.,-5.,0.,0.,False),(14.,0.,6.,0.,False),
            (20.,-5.,6.,0.,False),(14.,-10.,0.,.06,False),
            (14.,-14.,0.,.12,True),(14.,-14.,6.,.08,True),(14.,-17.,8.,.12,True),(14.,-17.,8.,.18,True),
            (14.,0.,0.,.18,True),(20.,0.,0.,.18,True)):
        yield dict(arm_roll=roll,shoulder_yaw=yaw,shoulder_drop=drop,outward=width,
                   follow_swing=track,extension=extension)

    # Combined collar, upper arm and elbow trials only for unanchored FK
    # gestures. The first fully inspected ordinary variant keeps priority.
    if motion=="laugh":
        yield dict(arm_roll=5.587,shoulder_yaw=-20.,shoulder_drop=-4.365,
                   outward=.069,follow_swing=True,extension=extension)
    if motion=="surprise":
        yield dict(arm_roll=10.8697,shoulder_yaw=-20.,shoulder_drop=11.9751,
                   outward=.1378,follow_swing=True,extension=extension)
    if motion=="explain":
        yield dict(arm_roll=7.558,shoulder_yaw=-6.165,shoulder_drop=12.94,
                   outward=.146,follow_swing=True,extension=extension,elbow_relief=1.)


def rest_trials(profile,motion=None):
    """Retain the first clear pose unless a closer, flatter pose is measured."""
    arm=min(profile["sides"][s]["arm_m"] for s in SIDES)
    if motion=="weight":
        # Compare against an already attached collision-free sleeve.
        # Reducing wrist spacing alone can increase shoulder abduction.
        candidates=((.12149,.02973,.21756,-.22573,-19.7678),
                    (.12030,.03071,.22462,-.22634,-19.81872),
                    (.11697,.03090,.24687,-.22916,-19.82404),
                    (.12046,.03278,.30361,-.12638,-17.33149),
                    (.12121,.03112,.29754,-.12429,-11.61414),
                    (.11791,.03586,.30912,-.10265,-16.79092),
                    (.13295,.06116,.29174,-.08698,-14.52313))
    elif motion=="nod":
        candidates=((.115691,.026138,.242714,-.225853,-20.),
                    (.115378,.025955,.242423,-.225053,-19.910711),
                    (.11843,.01826,.30109,-.16561,-8.8084))
    else:
        candidates=((.149872,.001595,.080461,-.233954,-18.690069),
                    (.15456,.002897,.063626,-.233842,-19.785772),
                    (.154569,.00219,.06372,-.234451,-16.329571),
                    (.15259,.00251,.08272,-.24179,-18.40417),
                    (.124039,.012669,.263488,-.170281,-12.24717),
                    (.12749,.00345,.24577,-.18937,-10.92209),
                    (.12079,.04133,.29966,-.09286,-16.54353))
    for dx,dz,out,distal,roll in candidates:
        if math.hypot(dx,dz)*arm<=.21*profile["shoulder_span_m"]:
            yield dict(socket=(arm*dx,arm*dz),outward=out,forearm_out=distal,arm_roll=roll)


def rest_change(prior,report,earlier,new):
    """Measure elbow/wrist spacing and upper-arm abduction in the shoulder frame."""
    if not earlier or [x[0] for x in earlier]!=[x[0] for x in new]:
        return dict(accepted=False)
    def measure(path,record):
        pts=np.array([row[1] for row in path],dtype=float)
        axis=pts[:,1]-pts[:,4]
        axis/=np.maximum(1.e-9,np.linalg.norm(axis,axis=1,keepdims=True))
        def along(vec):return np.sum(vec*axis,axis=1)
        values=[]
        for s,j,direction in (("L",1,1.),("R",4,-1.)):
            entry=record.get("shoulder_attachment",{}).get(s,{})
            if entry.get("visible_samples")!=len(pts) or "join_mm" not in entry:return
            upper=pts[:,j+1]-pts[:,j]
            angle=np.arcsin(np.clip(direction*along(upper)/np.maximum(
                np.linalg.norm(upper,axis=1),1.e-9),-1.,1.))
            values.append([entry["join_mm"],float(np.rad2deg(np.max(np.abs(angle))))])
        for j in (2,3):
            span=np.abs(along(pts[:,j]-pts[:,j+3]))*1000
            values.append([float(span[0]),float(span.max())])
        return np.array(values)
    a,b=measure(earlier,prior),measure(new,report)
    if a is None or b is None:return dict(accepted=False)
    return dict(accepted=bool((b<=a+.01).all() and b[3,1]+1<a[3,1] and b[2,1]<a[2,1]),
                fields=["L_join_mm_abduction_deg","R_join_mm_abduction_deg",
                        "elbow_start_peak_mm","wrist_start_peak_mm"],
                before=a.tolist(),after=b.tolist())
