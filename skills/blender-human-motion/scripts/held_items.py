"""Opt-in checks for rigid, bone-parented hand props on a measured FK take."""
import numpy as np
from contact import object_surface, transform

RULES={
    "held_cross":("手持ち品と身体の面が交差","接触する部位と小物の向き、肘の通り道を確認"),
    "held_gap":("持つ手と小物の面の接触が未確認","持ち手と手の隙間や完全な埋没を確認"),
    "held_drift":("手首に対して手持ち品の位置が変化","固定先や別のアニメーションの有無を確認"),
    "held_floor":("手持ち品が床より下にある","床の設定と手の高さを確認"),
}
ZONES=("head","torso","arm.L","arm.R","hand.L","hand.R","thigh.L","thigh.R","lower.L","lower.R")

def binding(r,objects,items,declared):
    """No winners chosen among variants. Never change visibility or parenting."""
    by_side={s:[row["name"] for row in items if row["side"]==s] for s in ("L","R")}
    conflicts={s:names for s,names in by_side.items() if len(names)>1}
    reason=None
    if conflicts:
        reason="同じ側に手持ち品の候補が複数あります。使用する物と表示を確認してください"
    elif not declared:
        reason="手持ち品の保持指定がありません"
    elif {s:[v] for s,v in declared.items()}!={s:v for s,v in by_side.items() if v}:
        reason="保持指定と実際の左右の手持ち品が一致しません"
    else:
        for row in items:
            obj=objects.get(row["name"])
            wrist=r.obj.pose.bones.get(r.names.get("hand."+row["side"],""))
            slot=r.obj.pose.bones.get(row["bone"])
            if (not obj or not wrist or not slot or slot!=wrist and wrist not in slot.parent_recursive
                    or obj.type!="MESH" or obj.modifiers or obj.constraints or obj.animation_data
                    or obj.children or obj.instance_type!="NONE" or obj.data.shape_keys or obj.data.animation_data
                    or obj.hide_render or obj.hide_viewport or not obj.visible_get() or not len(obj.data.polygons)
                    or abs(obj.matrix_world.to_3x3().determinant())<1.e-12
                    or any(b.constraints for b in (slot,*slot.parent_recursive))):
                reason="固定メッシュ、表示、手首との親子付けを確認してください "+row["name"]
                break
    return dict(active=not reason,reason=reason,conflicts=conflicts,declared=dict(declared or {}))


class HeldItems:
    def __init__(self,r,objects,rows,declared,missing):
        self.data=binding(r,objects,rows,declared)
        self.records={}
        self.reference={}
        if not self.data["active"]:
            if declared or self.data["conflicts"]:missing.add(self.data["reason"])
            return
        self.data["items"]={}
        for side,name in sorted(declared.items()):
            self.records[name]=(objects[name],"hand."+side,r.names["hand."+side])
            self.data["items"][name]=dict(samples=0,side=side,min_contact=None,max_drift_mm=0.,crossings={})

    def sample(self,graph,rig,parts,metres,floor,f,audit,missing):
        patches={}
        for name,(ob,role,bone) in self.records.items():
            ev=ob.evaluated_get(graph)
            patch=object_surface(ev)
            if (not patch or not np.isfinite(patch.xyz).all() or
                    any(not parts.get(zone) for zone in ZONES)):
                missing.add("手持ち品または身体の測定面が不足 "+name)
                continue
            mat=rig.matrix_world@rig.pose.bones[bone].matrix
            if abs(mat.to_3x3().determinant())<1.e-12:
                missing.add("手首の座標変換ができません "+role)
                continue
            rel=transform(mat.inverted(),patch.xyz)
            prior=self.reference.setdefault(name,rel)
            if prior.shape!=rel.shape:
                missing.add("手持ち品の頂点数が変化 "+name)
                continue
            drift=float(np.max(np.linalg.norm(transform(mat,prior)-patch.xyz,axis=1)))*metres*1000
            audit.record("held_drift",f,role,drift,.25,"mm",component=name)
            if floor is not None:
                audit.record("held_floor",f,role,max(0.,floor-patch.lo[2])*metres*1000,.25,"mm",component=name)
            item=self.data["items"][name]
            item["max_drift_mm"]=max(item["max_drift_mm"],drift)
            item["samples"]+=1
            for zone in ZONES:
                n=sum(patch.intersections(other) for other in parts[zone])
                if zone==role:
                    audit.record("held_gap",f,role,int(not n),0,"gap",component=name)
                    item["min_contact"]=min(n,item["min_contact"]) if item["min_contact"] is not None else n
                else:
                    audit.record("held_cross",f,zone,n,0,"triangle_pairs",component=name)
                    if n:item["crossings"][zone]=item["crossings"].get(zone,0)+1
            for other,surface in patches.items():
                n=patch.intersections(surface)
                audit.record("held_cross",f,role,n,0,"triangle_pairs",component=name+" / "+other)
                if n:item["crossings"][other]=item["crossings"].get(other,0)+1
            patches[name]=patch


def checked_slot(r,objects,options):
    """Only a named, unweighted leaf on the declared wrist's branch."""
    side,name=next(iter(options["grip_slots"].items()))
    ob=objects.get(options["held_items"][side])
    bone=r.obj.pose.bones.get(name)
    hand=r.obj.pose.bones.get(r.names.get("hand."+side,""))
    ad=r.obj.animation_data
    if (not ob or ob.parent!=r.obj or ob.parent_type!="BONE" or ob.parent_bone!=name or
            not bone or name in r.names.values() or not hand or hand not in bone.parent_recursive or
            bone.children or bone.constraints or any(bone.lock_rotation) or
            bone.lock_rotations_4d and bone.lock_rotation_w or
            any(abs(v-1)>1.e-6 for v in bone.scale) or
            ad and any(not d.mute for d in ad.drivers)):
        raise ValueError("指定した小物の固定先が、自由に回せる手の下の末端ボーンか確認してください "+name)
    for mesh in objects:
        if mesh.type!="MESH" or mesh.find_armature()!=r.obj:continue
        group=mesh.vertex_groups.get(name)
        if group and any(g.group==group.index and g.weight>0
                         for v in mesh.data.vertices for g in v.groups):
            raise ValueError("変形に使われるボーンを小物の持ち替えには利用できません "+name)
    return bone


def slot_trials(r,options,frames):
    """Pre-filter a fixed local orientation. Only the full bake can approve it."""
    import bpy,itertools,contact
    from audit import mesh_reference
    from mesh_strain import coords
    from rig import rotate,unit
    from mathutils import Vector
    scene=bpy.context.scene
    side,name=next(iter(options["grip_slots"].items()))
    hand="hand."+side
    item=scene.objects[options["held_items"][side]]
    bodies=[ob for ob,*_ in mesh_reference(r)]
    pools=contact.measurements(r,bodies)
    floor=options.get("floor_z",r.obj.matrix_world.translation.z)
    samples=[]
    for frame in frames:
        scene.frame_set(frame)
        graph=bpy.context.evaluated_depsgraph_get()
        rig=r.obj.evaluated_get(graph)
        m=rig.matrix_world@rig.pose.bones[name].matrix
        surface=object_surface(item.evaluated_get(graph))
        if not surface or abs(m.to_3x3().determinant())<1.e-12:return
        parts={}
        for ob in bodies:
            ev=ob.evaluated_get(graph)
            contact.add_surfaces(parts,pools[ob.name],ev.matrix_world,coords(ev.data.vertices))
        if any(not parts.get(k) for k in ZONES):return
        samples.append((m,transform(m.inverted(),surface.xyz),surface.faces,parts))
    for angle in (5.,10.,15.,20.,25.):
        for axis in itertools.product((-1,0,1),repeat=3):
            if not any(axis):continue
            shift=rotate(unit(Vector(axis)),angle).to_matrix().to_4x4()
            for m,points,faces,parts in samples:
                trial=contact.Patch(transform(m@shift,points),faces)
                if (trial.lo[2]<floor or not any(trial.intersections(p) for p in parts[hand])
                        or any(trial.intersections(p) for k in ZONES if k!=hand for p in parts[k])):
                    break
            else:yield (*axis,angle)
