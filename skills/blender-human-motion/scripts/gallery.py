"""Build a browseable .blend from separate, fully evaluated sample performances."""
import hashlib
import json
from pathlib import Path
import tempfile

import bpy

from animation import action_meta, generate, open_scene
from intent import normalize, from_text, OFFER_EXAMPLE


# The Japanese scene names also serve as the public offline gallery index.
MOTIONS = (
    ("stand", "楽に立つ", "姿勢"), ("weight", "右足に体重を移す", "姿勢"),
    ("turn", "振り返る", "姿勢"), ("cross", "腕を組む", "姿勢"),
    ("walk", "歩く", "移動"), ("run", "走る", "移動"),
    ("sit", "椅子に座る", "日常"), ("rise", "椅子から立つ", "日常"),
    ("squat", "しゃがむ", "日常"), ("pick", "カップを拾う", "日常"),
    ("palm_up", "手を差し出す", "身振り"), ("reach", "前に手を伸ばす", "身振り"),
    ("point", "指を差す", "身振り"), ("spread", "両手を広げる", "身振り"),
    ("shrug", "肩をすくめる", "身振り"), ("think", "考える", "身振り"),
)


def name_contact_object(rig, motion):
    """Blender object names are global even when their scenes are separate."""
    meta = action_meta(rig)
    item, = meta["sequence"]
    if "object" not in item:
        return
    old = item["object"]
    obj = bpy.context.scene.objects[old]
    obj.name = f"{old} · {motion}"
    item["object"] = obj.name
    for frame in meta["frames"].values():
        for target in frame["targets"].values():
            if target.get("grasp_object") == old:
                target["grasp_object"] = obj.name
    rig.obj.animation_data.action["hm_metadata"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))


def horizontal_travel(rig, scene):
    """Follow locomotion horizontally while preserving the vertical movement of the body."""
    if scene.get("hm_gallery_motion") not in ("walk", "run"):
        return {}
    offsets = {}
    for frame in range(1, scene.frame_end + 1):
        scene.frame_set(frame)
        actor = rig.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        point = actor.matrix_world @ actor.pose.bones[rig.names["hips"]].head
        if frame == 1:
            start = point.copy()
            up = (actor.matrix_world.to_3x3() @ rig.up).normalized()
        delta = point - start
        offsets[frame] = delta - up * delta.dot(up)
    scene.frame_set(1)
    return offsets


def place_camera(camera, position, offsets):
    camera.animation_data_clear()
    camera.location = position
    for frame, delta in offsets.items():
        camera.location = position + delta
        camera.keyframe_insert(data_path="location", frame=frame)
    camera.location = position


def set_view(rig, scene):
    offsets = horizontal_travel(rig, scene)
    world = rig.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()
    center = world @ rig.point("hips")
    basis = world.to_3x3()
    up, front, left = ((basis @ v).normalized() for v in (rig.up, rig.front, rig.left))
    height = (basis @ (rig.up * rig.height)).length
    direction = (front * .79 - left * .60 + up * .045).normalized()
    rotation = (-direction).to_track_quat("-Z", "Y")
    camera = bpy.data.objects.new("全身カメラ", bpy.data.cameras.new("全身"))
    scene.collection.objects.link(camera)
    place_camera(camera, center + direction * height * 4, offsets)
    camera.rotation_euler = rotation.to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.26 * height
    scene.render.resolution_x, scene.render.resolution_y = 720, 720
    scene.render.resolution_percentage = 100
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_shadows = True
    scene.frame_set(1)


def build_gallery(actor, output):
    records = []
    with tempfile.TemporaryDirectory(prefix="motion-gallery-") as temp:
        paths = []
        for index, (motion, title, group) in enumerate(MOTIONS, 1):
            rig = open_scene(None, model=actor)
            sentence = motion=="palm_up" and rig.obj.get("white_figure")
            request = from_text(OFFER_EXAMPLE) if sentence else {"motion":motion}
            generate(rig, normalize(request))
            if not sentence:
                name_contact_object(rig, motion)
            else:
                title="手を差し出して一拍待ち、下ろす"
            scene = bpy.context.scene
            scene.name = f"{index:02}  {title}"
            scene["hm_gallery_motion"] = motion
            rig.obj.animation_data.action.name = title
            set_view(rig, scene)
            path = Path(temp) / (motion + ".blend")
            bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
            paths.append(path)
            record={"motion": motion, "title": title, "group": group, "scene": scene.name,
                    "frames": scene.frame_end, "fps": scene.render.fps}
            if sentence:record["prompt"]=OFFER_EXAMPLE
            records.append(record)
        bpy.ops.wm.open_mainfile(filepath=str(paths[0]), load_ui=False, use_scripts=False)
        first = bpy.context.scene
        for path in paths[1:]:
            with bpy.data.libraries.load(str(path), link=False) as (src, dst):
                dst.scenes = list(src.scenes)
        # Every take uses the same packed clothing images.
        images = {}
        for img in list(bpy.data.images):
            if img.packed_file:
                key = hashlib.sha256(img.packed_file.data).digest()
                if key in images:
                    img.user_remap(images[key])
                    bpy.data.images.remove(img)
                else:
                    images[key] = img
        bpy.context.window.scene = first
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    space = area.spaces.active
                    space.region_3d.view_perspective = "CAMERA"
                    space.overlay.show_overlays = False
                    space.shading.color_type = "TEXTURE"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)
    return {"actor": actor, "takes": records}
