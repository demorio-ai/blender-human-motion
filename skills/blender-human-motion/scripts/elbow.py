"""Authored elbow-path constraints. Angles describe a requested pose, not a ROM limit."""
import math
from mathutils import Vector

from rig import SIDES, project, rotate


def arm_roles(side):
    return tuple(role+"."+side for role in ("upper_arm", "forearm", "hand"))


def swivel(shoulder, elbow, wrist, guide):
    """Signed current-to-guide angle and chord axis in the supplied coordinate space."""
    chord = wrist-shoulder
    reach = (elbow-shoulder).length + (wrist-elbow).length
    if reach <= 1e-8 or chord.length <= .002 * reach:
        return None, None, "肩と手首が近く回転軸を特定できない"
    axis = chord.normalized()
    current = project(elbow-shoulder, axis)
    toward = guide-shoulder
    wanted = project(toward, axis)
    if current.length <= .002 * reach:
        return None, None, "肘が肩と手首を結ぶ軸に近い"
    if wanted.length <= max(.002 * reach, toward.length * 1e-5):
        return None, None, "肘ガイドが肩と手首を結ぶ軸に近い"
    radians = math.atan2(axis.dot(current.cross(wanted)), current.dot(wanted))
    return math.degrees(radians), axis, None


def local_target(pose, side, guide, world):
    if "world" in guide:
        return world.inverted() @ Vector(guide["world"])
    if "chest" not in pose.rig.names:
        raise ValueError("胸の対応がなく体幹基準の方向を復元できない")
    roles = arm_roles(side)
    shoulder = pose.point(roles[0])
    length = sum((pose.point(a)-pose.point(b)).length for a,b in zip(roles,roles[1:]))
    direction = pose.delta("chest") @ pose.rig.vec(*guide["torso_direction"])
    return shoulder + direction.normalized()*length


def measure_guide(pose, side, guide, world):
    roles = arm_roles(side)
    if any(role not in pose.rig.names for role in roles):
        return None, "肩・肘・手首のボーン対応が不足"
    points = [world @ pose.point(role) for role in roles]
    if "world" in guide:
        target = Vector(guide["world"])
    else:
        try:
            target = world @ local_target(pose, side, guide, world)
        except ValueError as err:
            return None, str(err)
    signed, _, reason = swivel(*points, target)
    return signed, reason


def rotate_arm_plane(pose, side, axis, degrees):
    roles = arm_roles(side)
    upper, fore, hand = [pose.delta(role).copy() for role in roles]
    turn = rotate(axis, degrees)
    pose.set_delta(roles[0], turn @ upper)
    pose.set_delta(roles[1], turn @ fore)
    pose.set_delta(roles[2], hand)


def fit_guide(pose, side, guide, world):
    points = [pose.point(role).copy() for role in arm_roles(side)]
    try:
        local = local_target(pose,side,guide,world)
    except ValueError:
        return "肘ガイドをリグの座標に変換できない"
    degrees, axis, why = swivel(*points, local)
    if degrees is None:
        return why
    if abs(degrees) >= 179.5:
        return "ほぼ半回転で通り道を一意に選べない"
    rotate_arm_plane(pose, side, axis, degrees)
    return None


def offset_elbow(pose, side, amount):
    if abs(amount) < 1e-7:
        return
    shoulder, elbow, hand = [pose.point(role) for role in arm_roles(side)]
    rig = pose.rig
    torso = "chest" if "chest" in rig.names else "hips"
    lateral = (pose.delta(torso) @ rig.left) * (1 if side == "L" else -1)
    wanted = lateral * (1 if amount>0 else -1)
    target = shoulder + wanted * (hand-shoulder).length
    toward, axis, _ = swivel(shoulder, elbow, hand, target)
    if toward is not None:
        radial = project(elbow-shoulder,axis)
        arm_length = (elbow-shoulder).length + (hand-elbow).length
        # At a lateral extremum neither direction helps. Fade continuously there.
        tangent = axis.cross(radial.normalized()).dot(wanted)
        distance_cap = .03 * arm_length * abs(amount)/8
        angle_cap = math.degrees(2*math.asin(min(1,distance_cap/(2*radial.length))))
        degrees = math.copysign(min(abs(toward),abs(amount*tangent),angle_cap),toward)
        rotate_arm_plane(pose, side, axis, degrees)


def capture_reference(rig, first, last, sides, tolerance):
    import bpy
    from animation import evaluated_pose
    rig.require(["chest", *(role for side in sides for role in arm_roles(side))])
    scene = bpy.context.scene
    saved = scene.frame_current, scene.frame_subframe
    if not 0 <= last-first <= 24000:
        raise ValueError("記録のフレーム範囲を確認してください")
    samples, skipped = [], []
    try:
        for frame in range(first,last+1):
            scene.frame_set(frame)
            pose = evaluated_pose(rig,rig.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            chest = pose.delta("chest").inverted()
            sample = {}
            for side in sides:
                shoulder, elbow, hand = [pose.point(role) for role in arm_roles(side)]
                _, axis, reason = swivel(shoulder,elbow,hand,elbow)
                if reason:
                    skipped.append({"frame":frame,"side":side,"reason":reason})
                    continue
                v = chest @ project(elbow-shoulder,axis).normalized()
                sample[side] = [v.dot(a) for a in (rig.left,rig.front,rig.up)]
            samples.append(sample)
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    return {"format":"hm-elbow-guide/1","source_frames":[first,last],"source_fps":scene.render.fps/scene.render.fps_base,
            "sides":list(sides),"tolerance_deg":tolerance,"samples":samples,"skipped":skipped}


def reference_constraints(reference, first, last, explicit=None):
    """Map endpoints to endpoints, preserving holes and ambiguous half-turns as unknown."""
    from intent import number
    if not isinstance(reference,dict) or reference.get("format")!="hm-elbow-guide/1":
        raise ValueError("肘参照の形式が異なります")
    samples, sides, span = (reference.get(key) for key in ("samples","sides","source_frames"))
    if (not isinstance(span,list) or len(span)!=2 or not all(type(v) is int for v in span)
            or not isinstance(samples,list) or not 1<=len(samples)<=24001 or len(samples)!=span[1]-span[0]+1
            or not isinstance(sides,list) or not 1<=len(sides)<=2 or any(s not in SIDES for s in sides)
            or len(set(sides))!=len(sides) or not 0<=last-first<=24000):
        raise ValueError("参照する左右またはフレーム数が不正です")
    tolerance = number(reference.get("tolerance_deg"),0,180,"tolerance_deg")
    number(reference.get("source_fps"),1e-6,100000,"source_fps")
    for row in samples:
        if not isinstance(row,dict) or set(row)-set(sides):
            raise ValueError("肘参照の左右が不正です")
        for xyz in row.values():
            if not isinstance(xyz,list) or len(xyz)!=3:
                raise ValueError("肘参照の方向は3要素です")
            for value in xyz: number(value,-1.001,1.001,"torso_direction")
            if abs(Vector(xyz).length-1)>.001:
                raise ValueError("肘参照の方向は単位ベクトルで指定してください")
    result = dict(explicit or {})
    frames = dict(result.get("frames",{}))
    missing = []
    for frame in range(first,last+1):
        # Integer arithmetic keeps an exact source sample independent of its neighbour.
        denom = max(1,last-first)
        i, remainder = divmod((frame-first)*(len(samples)-1),denom)
        j = i + bool(remainder)
        data = dict(frames.get(str(frame),{}))
        guides = dict(data.get("elbow_guides",{}))
        for side in sides:
            if side in guides:
                raise ValueError(f"{frame}/{side}には参照と明示ガイドの両方があります")
            if side not in samples[i] or side not in samples[j]:
                missing.append({"frame":frame,"side":side,"reason":"参照元の方向を測定できない"})
                continue
            a,b = Vector(samples[i][side]), Vector(samples[j][side])
            if remainder and a.dot(b)<-.9999:
                missing.append({"frame":frame,"side":side,"reason":"参照方向が対向し補間を一意に決められない"})
                continue
            direction = a.slerp(b,remainder/denom) if remainder else a
            guides[side] = {"torso_direction":list(direction),"tolerance_deg":tolerance}
        frames[str(frame)] = {**data,"elbow_guides":guides}
    result.update(frames=frames, elbow_reference_skipped=missing)
    return result
