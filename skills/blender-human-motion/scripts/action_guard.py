"""Compare authored animation data without writing identifiers into a user's Action."""
from array import array
from hashlib import sha256
import bpy


def require_compatible_file():
    saved=tuple(bpy.data.version[:2])
    app=tuple(bpy.app.version[:2])
    if saved>app:
        raise ValueError(f"Blender {saved[0]}.{saved[1]} で保存された作品です。"
                         f"同じ版かそれ以降で開き直してください（実行中 {app[0]}.{app[1]}）")


def channels(action,slot):
    if action.is_action_layered:
        for i,layer in enumerate(action.layers):
            for j,strip in enumerate(layer.strips):
                for bag in strip.channelbags:
                    if slot is None or bag.slot_handle==slot.handle:
                        for curve in bag.fcurves:
                            yield i,j,curve
    elif hasattr(action,"fcurves"):
        for curve in action.fcurves:
            yield 0,0,curve


def action_signature(action,slot):
    """Hash the selected slot's F-curves, not viewport selection or the current frame."""
    if action is None:return None
    h=sha256()
    def add(*fields):
        h.update(repr(fields).encode("utf8"))
        h.update(b"\0")
    add(slot.identifier if slot else None)
    for i,j,fc in channels(action,slot):
        keys=fc.keyframe_points
        samples=fc.sampled_points
        add(i,j,fc.data_path,fc.array_index,fc.mute,fc.extrapolation,len(keys),len(samples))
        for seq,attr in ((keys,"co"),(keys,"handle_left"),(keys,"handle_right"),(samples,"co")):
            if len(seq):
                data=array("f",[0.])*(len(seq)*2)
                seq.foreach_get(attr,data)
                h.update(data)
        for k in keys:
            add(k.interpolation,k.easing,k.handle_left_type,k.handle_right_type,
                k.amplitude,k.back,k.period)
        for modifier in fc.modifiers:
            add(modifier.type)
            for prop in modifier.bl_rna.properties:
                if prop.is_readonly or prop.type not in {"BOOLEAN","INT","FLOAT","ENUM"} or prop.identifier=="active":
                    continue
                value=getattr(modifier,prop.identifier)
                add(prop.identifier,tuple(value) if getattr(prop,"is_array",False) else value)
    return h.hexdigest()
