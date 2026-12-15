"""Bilateral hip/knee angles in rest anatomical frames, independent of edit-bone roll."""
import json
import math
from pathlib import Path

from posture import DEEP, axial_angle, axial_offset, hip_bounds
from rig import SIDES, clamp, project, rotate, unit

DATA = Path(__file__).resolve().parents[1] / "anatomy"
STUDIES = json.loads((DATA / "leg-postures.json").read_text("utf8"))
REFERENCE = json.loads((DATA / "reference-legs.json").read_text("utf8"))
POLICY = STUDIES["animation_screen"]
EPS = .001  # degrees, for roundoff at a measured endpoint


def validate_profile(profile):
    def degree(n):
        return type(n) in (int, float) and math.isfinite(n) and abs(n) <= 180

    if not isinstance(profile, dict) or type(profile.get("schema")) is not int or profile["schema"] not in (1,2):
        raise ValueError("脚の校正JSONは schema 1 または 2 が必要です")
    signature=profile.get("rig_sha256")
    if profile["schema"]==2:
        if not isinstance(signature,str) or len(signature)!=64 or any(c not in "0123456789abcdef" for c in signature):
            raise ValueError("脚の校正に骨格の照合値がありません")
    elif "rig_sha256" in profile:
        raise ValueError("骨格の照合値を使う脚の校正には schema 2 が必要です")
    if not isinstance(profile.get("label"), str) or not 0 < len(profile["label"]) <= 160:
        raise ValueError("脚の校正には由来を示す label が必要です")
    sides = profile.get("sides")
    if not isinstance(sides, dict) or not sides or sides.keys() - set(SIDES):
        raise ValueError("脚の校正は L・R 別に指定します")
    for joints in sides.values():
        if not isinstance(joints, dict) or not joints or joints.keys() - {"hip", "knee"}:
            raise ValueError("脚の校正には hip または knee を指定します")
        for joint, data in joints.items():
            fields = ("rest_flexion", "rest_abduction") if joint == "hip" else ("rest_flexion",)
            if not isinstance(data, dict) or set(data) != {*fields, "neutral"} or not all(degree(data[k]) for k in fields):
                raise ValueError("脚の静止時の解剖学的角度を確認してください")
            rows = data["neutral"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
                raise ValueError("中立姿勢の実測点が必要です")
            previous = -math.inf
            for row in rows:
                if (not isinstance(row, list) or len(row) != (2 if joint == "hip" else 3)
                        or not all(degree(n) for n in row) or row[0] <= previous):
                    raise ValueError("中立姿勢は屈曲角の昇順に指定してください")
                previous = row[0]
    return profile


def rig_signature(r):
    """Bind sampled calibrations to armature-local leg geometry and mapping."""
    import hashlib
    data=[]
    for role in ("head","hips","thigh.L","thigh.R","shin.L","shin.R","foot.L","foot.R"):
        if role not in r.names:
            data.append([role,None])
            continue
        b=r.obj.data.bones[r.names[role]]
        data.append([role,b.name,[q.name for q in b.parent_recursive],
                     [round(x,6) or 0. for x in b.head_local],
                     [round(x,6) or 0. for row in b.matrix_local.to_3x3() for x in row]])
    return hashlib.sha256(json.dumps(data,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def for_rig(profile,r):
    if profile is not None:
        validate_profile(profile)
        if profile["schema"]==2 and profile["rig_sha256"]!=rig_signature(r):
            raise ValueError("脚の校正と骨格の対応・初期姿勢が一致しません。元のリグと中立フレームを確認してください")
    return profile


def stored_profile(obj):
    """Recognise only the exact mechanical calibration from the bundled legacy asset."""
    raw = obj.get("hm_leg_profile")
    if not raw:
        return REFERENCE if obj.get("hm_sample") else None
    profile = validate_profile(json.loads(raw))
    label = "White FK · rest-pose mechanical zero"
    if (obj.get("hm_bundled_actor") and obj.get("white_figure") and obj.get("hm_actor") == "female"
            and profile == {"schema": 1, "label": label, "sides": {s: {
                "hip": {"rest_flexion": 0, "rest_abduction": 0, "neutral": [[0, 0], [90, 0]]},
                "knee": {"rest_flexion": 0, "neutral": [[0, 0, 0], [45, 0, 0], [90, 0, 0]]}
            } for s in SIDES}}):
        return dict(REFERENCE, label=label)
    return profile


def leg_axes(r):
    result = {}
    for s in SIDES:
        for joint, proximal, role, end in (
                ("hip", "hips", "thigh."+s, "shin."+s),
                ("knee", "thigh."+s, "shin."+s, "foot."+s)):
            if not all(name in r.names for name in (proximal, role, end)):
                continue
            parent = r.obj.data.bones[r.names[proximal]]
            if parent not in r.obj.data.bones[r.names[role]].parent_recursive:
                continue
            shaft = r.point(end) - r.point(role)
            if shaft.length < 1e-6:
                continue
            shaft.normalize()
            sagittal = project(r.front if joint == "hip" else -r.front, shaft)
            if sagittal.length < 1e-5:
                continue
            sagittal.normalize()
            out = shaft.cross(sagittal)
            if abs(out.dot(r.left)) < 1e-4:
                continue
            side_sign = 1 if s == "L" else -1
            if out.dot(r.left)*side_sign < 0:
                out.negate()
            result[joint, s] = proximal, role, shaft, sagittal, out
    return result


def bracket(rows, flexion):
    """Return the measured interval only. Never extrapolate a neutral or a study."""
    if flexion is None or flexion < rows[0][0] - EPS or flexion > rows[-1][0] + EPS:
        return None
    if len(rows) == 1:
        return rows[0], rows[0], 0
    for a, b in zip(rows, rows[1:]):
        if flexion <= b[0] + EPS:
            return a, b, clamp((flexion-a[0])/(b[0]-a[0]), 0, 1)


def interpolate(rows, flexion):
    interval = bracket(rows, flexion)
    if interval is None:
        return None
    a, b, t = interval
    return tuple(lo + (hi-lo)*t for lo, hi in zip(a[1:], b[1:]))


def study_curve(rows, negative, positive):
    def endpoint(row, direction):
        mean, sd = row[direction]
        return mean + POLICY["sd_multiplier"] * sd
    return [(row["flexion"], -endpoint(row, negative), endpoint(row, positive)) for row in rows]


KNEE_IR = study_curve(STUDIES["knee"]["anchors"], "external", "internal")
KNEE_VV = study_curve(STUDIES["knee"]["anchors"], "varus", "valgus")


def measure(p, joint, s):
    proximal, role, shaft, sagittal, out = p.rig.leg_axes[joint, s]
    rel = (p.delta(proximal).inverted() @ p.delta(role)).normalized()
    return components(rel,shaft,sagittal,out,s)


def components(rel,shaft,sagittal,out,s):
    ray = rel @ shaft
    along, bend = ray.dot(shaft), ray.dot(sagittal)
    plane = math.hypot(along, bend)
    flexion = math.degrees(math.atan2(bend, along)) if plane > 1e-6 else None
    frontal = math.degrees(math.atan2(ray.dot(out), plane))
    # q = shortest swing @ twist around the rest shaft. At an antipodal shaft
    # the rotation axis of the shortest swing and hence twist are not unique.
    axial = rel.x*shaft.x + rel.y*shaft.y + rel.z*shaft.z
    twist = None
    if math.hypot(axial, rel.w) > 1e-6:
        raw = math.degrees(2*math.atan2(axial, rel.w))
        twist = ((raw+180) % 360-180) * (1 if s == "L" else -1)
    return flexion, frontal, twist


def calibration(r, joint, s):
    return (r.leg_profile or {}).get("sides", {}).get(s, {}).get(joint)


def posture_limits(r, joint, s, raw, knee_flexion=None, *, mechanical=False):
    """Map component to (measured angle, calibrated center, offsets lo/hi, source)."""
    flexion, frontal, internal = raw
    profile = None if mechanical else calibration(r, joint, s)
    flexion = None if flexion is None else flexion + (profile or {}).get("rest_flexion", 0)
    neutral = (0.,0.) if mechanical else interpolate(profile["neutral"], flexion) if profile else None
    values = {}
    def add(name, angle, center, bounds, source):
        reason = ("singular" if angle is None else "uncalibrated" if not (profile or mechanical) else
                  "outside_reference" if bounds is None or center is None else None)
        values[name] = (angle, center, bounds, source, reason)

    center = neutral[0] if neutral else None
    if joint == "hip":
        frontal += (profile or {}).get("rest_abduction", 0)
        bounds, twist = hip_bounds(flexion, frontal, bracket, interpolate)
        add("hip_abduction", frontal, 0, bounds, "vanArkel2015.F2")
        # Earlier calibrations store twist, not sequential angles. A neutral
        # sample is defined on the zero-abduction line, where the two agree.
        seq = axial_angle(internal, raw[0], raw[1])
        add("hip_internal_rotation", seq, center, twist, "vanArkel2015.F3")
    else:
        deep = flexion is not None and flexion > 90+EPS
        source = "Seiferheld2026.F2" if deep else "Roth2015.T1"
        axial, coronal = (DEEP["axial"], DEEP["frontal"]) if deep else (KNEE_IR, KNEE_VV)
        add("knee_internal_rotation", internal, center, interpolate(axial, flexion), source)
        add("knee_valgus", frontal, neutral[1] if neutral else None, interpolate(coronal, flexion), source)
    return flexion, values


def bounds_for_style(center, bounds, style):
    margin = POLICY["margin_deg"]
    return center + bounds[0]*style-margin, center + bounds[1]*style+margin


def leg_readings(p, s):
    r = p.rig
    raw = {j: measure(p, j, s) for j in ("hip", "knee") if (j, s) in r.leg_axes}
    knee = raw.get("knee", (None,))[0]
    if knee is not None:
        knee += (calibration(r, "knee", s) or {}).get("rest_flexion", 0)
    for joint, angles in raw.items():
        flexion, values = posture_limits(r, joint, s, angles, knee)
        yield joint, flexion, values


def set_angles(p, joint, s, flexion, frontal, internal):
    proximal, role, shaft, sagittal, outward = p.rig.leg_axes[joint, s]
    x, y = math.radians(flexion), math.radians(frontal)
    target = (shaft*math.cos(x) + sagittal*math.sin(x))*math.cos(y) + outward*math.sin(y)
    swing = shaft.rotation_difference(unit(target))
    p.set_delta(role, p.delta(proximal) @ swing @ rotate(shaft, internal*(1 if s == "L" else -1)))


def project_joint(p, joint, s, style, knee_flexion=None):
    r = p.rig
    if (joint, s) not in r.leg_axes or not calibration(r, joint, s):
        return False
    raw = measure(p, joint, s)
    flex, front, twist = raw
    if flex is None or twist is None:
        return False
    _, checks = posture_limits(r, joint, s, raw, knee_flexion)
    changed = False
    for component in checks:
        # Re-query after frontal correction: the axial interval is coupled.
        if changed:
            _, checks = posture_limits(r, joint, s, (flex, front, twist), knee_flexion)
        angle, center, offsets, source, reason = checks[component]
        if reason or source=="Seiferheld2026.F2":
            continue
        lo, hi = bounds_for_style(center, offsets, style)
        if lo-.0001 <= angle <= hi+.0001:
            continue
        # Retain a small numerical clearance inside the reporting threshold.
        correction = clamp(angle, lo+.05, hi-.05) - angle
        if component.endswith("rotation"):
            twist += correction
        else:
            if joint=="hip":
                twist += axial_offset(flex,front)-axial_offset(flex,front+correction)
            front += correction
        changed = True
    if changed:
        set_angles(p, joint, s, flex, front, twist)
    return changed


def project_leg(p, s, style, planted):
    """Repair axes in proximal order. Protect the position and heading of a planted foot."""
    r = p.rig
    if not r.leg_profile or ("knee", s) not in r.leg_axes:
        return False
    foot = "foot."+s
    knee_angle = measure(p, "knee", s)[0]
    if knee_angle is not None:
        knee_angle += (calibration(r, "knee", s) or {}).get("rest_flexion", 0)
    original = p.q.copy() if planted else None
    if planted:
        ankle, heading = p.point(foot).copy(), p.delta(foot).copy()
    hip_changed = project_joint(p, "hip", s, style, knee_angle)
    knee_changed = project_joint(p, "knee", s, style)
    if planted and (hip_changed or knee_changed):
        from controls import foot_lock
        # Keep actual foot placement and the knee bend plane where possible. Avoid
        # transferring an arbitrarily large twist into the unmeasured ankle joint.
        before = p.parent_delta(foot).inverted() @ p.delta(foot)
        foot_lock(p, s, ankle, heading, preserve_bend=True)
        p.set_delta(foot, heading)
        after = p.parent_delta(foot).inverted() @ p.delta(foot)
        change = 2*math.degrees(math.acos(clamp(abs(before.normalized().dot(after.normalized())), 0, 1)))
        if (p.point(foot)-ankle).length > .0005*r.height or change > 5:
            p.q = original
            p.cache.clear()
            return False
    return hip_changed or knee_changed


def fit_generated_stance(p, s, turn, style, knee_out=0.):
    """Keep authored ankle positions and foot headings. Aim the flexing knee along the foot."""
    from rig import solve_limb
    r = p.rig
    if ("knee",s) not in r.leg_axes or not calibration(r,"knee",s):
        return
    authored_internal = measure(p, "knee", s)[2]
    if authored_internal is None:
        return
    foot = "foot."+s
    heading, target = p.delta(foot).copy(), p.point(foot).copy()
    pole = heading @ r.front
    if turn:
        pelvis=p.delta("hips")
        pole=pole.lerp(pelvis @ r.front, .5)
        if knee_out:pole+=(pelvis @ r.left)*(1 if s=="L" else -1)*knee_out
    solve_limb(p, ("thigh."+s,"shin."+s,foot), target, pole, -r.front)
    flexion, frontal, internal = measure(p,"knee",s)
    if flexion is not None and internal is not None:
        # The two-link position solve has an arbitrary zero for tibial roll.
        # Restore the captured rotation, projecting only its out-of-range part.
        _, checks = posture_limits(r,"knee",s,(flexion,frontal,authored_internal))
        _,center,offsets,source,reason = checks["knee_internal_rotation"]
        if not reason and source!="Seiferheld2026.F2":
            lo,hi = bounds_for_style(center,offsets,style)
            if authored_internal < lo or authored_internal > hi:
                authored_internal = clamp(authored_internal,lo+.05,hi-.05)
        set_angles(p,"knee",s,flexion,frontal,authored_internal)
    p.set_delta(foot, heading)


def sample_profile(r, request, scene):
    """Capture neutral rotations from explicitly selected poses on the user's rig."""
    import bpy
    from animation import evaluated_pose
    if not isinstance(request, dict) or not isinstance(request.get("sides"), dict):
        raise ValueError("中立フレームを左右・関節別に指定してください")
    r.require()
    result = {"schema": 2, "label": request.get("label"), "rig_sha256":rig_signature(r), "sides": {}}
    saved, sub = scene.frame_current, scene.frame_subframe
    try:
        for s, joints in request["sides"].items():
            if s not in SIDES or not isinstance(joints, dict):
                raise ValueError("校正の左右と関節を確認してください")
            captured = result["sides"][s] = {}
            for joint, record in joints.items():
                if (joint, s) not in r.leg_axes or not isinstance(record, dict):
                    raise ValueError("校正する関節の対応を確認してください")
                fields = {"rest_flexion","rest_abduction"} if joint == "hip" else {"rest_flexion"}
                if (set(record) != fields | {"frames"} or
                        not isinstance(record["frames"], list) or not 1 <= len(record["frames"]) <= 64 or
                        not all(type(record[k]) in (int,float) and abs(record[k]) <= 180 for k in fields)):
                    raise ValueError("校正フレームと静止角の形式を確認してください")
                entry = captured[joint] = {k: record[k] for k in fields}
                samples = []
                for f in record["frames"]:
                    if type(f) is not int or not scene.frame_start <= f <= scene.frame_end:
                        raise ValueError("校正フレームがシーンの区間外です")
                    scene.frame_set(f)
                    evaluated = r.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    flexion, frontal, axial = measure(evaluated_pose(r,evaluated), joint, s)
                    if axial is None or flexion is None:
                        raise ValueError("中立フレームで脚の軸を決定できません")
                    values = [flexion + record["rest_flexion"], axial]
                    if joint == "knee":
                        values.append(frontal)
                    samples.append([round(x,4) for x in values])
                entry["neutral"] = sorted(samples)
        return validate_profile(result)
    finally:
        scene.frame_set(saved, subframe=sub)
