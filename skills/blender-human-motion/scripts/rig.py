"""Resolve semantic joints and do rest-relative FK in armature space."""
import json
import math
import re

from mathutils import Matrix, Quaternion, Vector

SIDES = ("L", "R")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
IDENTITY = Quaternion((1, 0, 0, 0))
ZERO = Vector((0, 0, 0))


def unit(v):
    if v.length < 1e-7:
        raise ValueError("方向を決めるための骨またはランドマークの長さが不足しています")
    return v.normalized()


def project(v, axis):
    return v - axis * v.dot(axis)


def clamp(n, lo, hi):
    return min(hi, max(lo, n))


def rotate(axis, degrees):
    return Quaternion(unit(axis), math.radians(degrees))


def basis(direction, secondary):
    x = unit(direction)
    y = unit(project(secondary, x))
    return Matrix((x, y, x.cross(y))).transposed().to_quaternion()


def alignment(rest_dir, rest_ref, target_dir, target_ref):
    return basis(target_dir, target_ref) @ basis(rest_dir, rest_ref).inverted()


def signed_angle(a, b, axis):
    a, b = project(a, axis), project(b, axis)
    if min(a.length, b.length) < 1e-7:
        return 0.0
    return math.degrees(math.atan2(axis.dot(a.cross(b)), a.dot(b)))


def angle(a, b):
    return math.degrees(a.angle(b, 0.0))


def norm(name):
    clean = re.sub("[^a-z0-9]", "", name.split(":")[-1].lower())
    return re.sub("^mixamorig[0-9]*","",clean)


def aliases():
    table = {"hips": ["pelvis", "hips", "spine", "DEF-spine"], "spine": ["spine_01", "spine1", "DEF-spine.001"],
             "chest": ["spine_03", "spine2", "chest", "DEF-spine.003"], "neck": ["neck_01", "neck", "DEF-spine.004"],
             "head": ["Head", "DEF-spine.006"]}
    for side, long in (("L", "Left"), ("R", "Right")):
        for role, unreal, mixamo, rigify in (
            ("clavicle","clavicle","Shoulder","shoulder"), ("upper_arm","upperarm","Arm","upper_arm"),
            ("forearm","lowerarm","ForeArm","forearm"), ("hand","hand","Hand","hand"),
            ("thigh","thigh","UpLeg","thigh"), ("shin","calf","Leg","shin"),
            ("foot","foot","Foot","foot"), ("toe","ball","ToeBase","toe")):
            table[role+"."+side] = [unreal+"_"+side, long+mixamo, "DEF-"+rigify+"."+side, rigify+"."+side]
        for digit in DIGITS:
            for n in range(1,4):
                prefix = "thumb" if digit == "thumb" else "f_"+digit
                table[f"{digit}{n}.{side}"] = [f"{digit}_0{n}_{side}", f"{long}Hand{digit.title()}{n}",
                                               f"DEF-{prefix}.0{n}.{side}", f"{prefix}.0{n}.{side}"]
    # A Mixamo "Spine" is lumbar. It is only a hips alias for Rigify without DEF names
    # when explicitly mapped, so a missing pelvis can never silently become Spine.
    table["hips"].remove("spine")
    table["spine"].append("Spine")
    return table


class MappingError(ValueError):
    pass


def biped_candidates(bones):
    """Match canonical Biped names only within their own pelvis and verified chains."""
    result, rejected = {}, {}
    groups = {}
    for bone in bones:
        match = re.fullmatch(r"((?:.*:)?Bip\d+)[ _]+(.+)", bone.name, re.IGNORECASE)
        if match:
            label = re.sub(r"[ _]+", " ", match[2]).casefold()
            groups.setdefault(match[1].casefold(), {}).setdefault(label, []).append(bone)
    for family in groups.values():
        signature = ("spine", "l thigh", "r thigh")
        roots = [b for b in family.get("pelvis", [])
                 if all(any(b in child.parent_recursive for child in family.get(name, [])) for name in signature)]
        if not roots:
            continue
        schema = [("hips", "Pelvis", None), ("spine", "Spine", "hips"),
                  ("chest", "Spine2", "spine"), ("neck", "Neck", "spine"), ("head", "Head", "neck")]
        for side in SIDES:
            for role, label, parent in (("clavicle","Clavicle","spine"), ("upper_arm","UpperArm","clavicle"),
                    ("forearm","Forearm","upper_arm"), ("hand","Hand","forearm"), ("thigh","Thigh","hips"),
                    ("shin","Calf","thigh"), ("foot","Foot","shin"), ("toe","Toe0","foot")):
                schema.append((role+"."+side, side+" "+label, parent if parent in ("hips","spine") else parent+"."+side))
            for index, digit in enumerate(DIGITS):
                for segment, suffix in enumerate(("", "1", "2"), 1):
                    parent = "hand" if segment == 1 else digit+str(segment-1)
                    schema.append((f"{digit}{segment}.{side}", f"{side} Finger{index}{suffix}", parent+"."+side))
        verified = {}
        for role, label, parent_role in schema:
            candidates = family.get(label.casefold(), [])
            if not candidates:
                continue
            if len(candidates) != 1:
                rejected.setdefault(role, []).extend(b.name for b in candidates)
                continue
            bone = candidates[0]
            if parent_role and (parent_role not in verified or verified[parent_role] not in bone.parent_recursive):
                rejected.setdefault(role, []).append(bone.name)
                continue
            verified[role] = bone
            result.setdefault(role, []).append(bone.name)
    return result, rejected


def humanoid_chains(bones,by_name):
    """Only consume a full, paired humanoid hierarchy. Never infer a side from world X."""
    names={}
    def resolve(role,*labels):
        matches={name for label in labels for name in by_name.get(norm(label),())}
        if len(matches)==1:names[role]=bones[matches.pop()]
    for key in ("hips","spine","chest","neck","head"):
        resolve(key,key,"J_Bip_C_"+key)
    chains=[("hips","spine","chest","neck","head")]
    for s,label in (("L","Left"),("R","Right")):
        for part,alias in (("upper_arm","UpperArm"),("forearm","LowerArm"),("hand","Hand"),
                           ("thigh","UpperLeg"),("shin","LowerLeg"),("foot","Foot"),
                           ("clavicle","Shoulder"),("toe","Toes")):
            resolve(part+"."+s,label+alias,"J_Bip_"+s+"_"+alias)
        chains.extend((("chest","upper_arm."+s,"forearm."+s,"hand."+s),
                       ("hips","thigh."+s,"shin."+s,"foot."+s)))
    for chain in chains:
        if any(k not in names for k in chain):return {}
        for a,b in zip(chain,chain[1:]):
            parent,child=names[a],names[b]
            if parent not in child.parent_recursive or (child.head_local-parent.head_local).length<1.e-6:return {}
    up=names["head"].head_local-names["hips"].head_local
    if up.length<1.e-6:return {}
    def span(part):
        return project(names[part+".L"].head_local-names[part+".R"].head_local,up.normalized())
    if span("thigh").dot(span("upper_arm"))<=1.e-9:return {}
    for side in SIDES:
        for a,b in (("clavicle","upper_arm"),("foot","toe")):
            start,end=a+"."+side,b+"."+side
            if start in names and end in names and names[start] not in names[end].parent_recursive:
                names.pop(start if a=="clavicle" else end)
        for digit in DIGITS:
            parent=names["hand."+side]
            for n in (1,2,3):
                role=digit+str(n)+"."+side
                resolve(role,"J_Bip_"+side+"_"+("Little" if digit=="pinky" else digit)+str(n))
                if role not in names or names[role].parent!=parent:
                    names.pop(role,None)
                    break
                parent=names[role]
    return {k:b.name for k,b in names.items()}


def joint_chains(bones):
    """Numbered joint names are not necessarily ordered. Require the complete
    pelvis, axial chain and both paired branches before trusting their order."""
    groups={}
    for bone in bones:
        label=re.fullmatch(r"(?:skeleton)?(torso|neck|arm|leg)joint([lr]?)\d*",norm(bone.name))
        if label:
            groups.setdefault((label[1],label[2]),[]).append(bone)
    matched={}
    def chain(kind,side,roles,parent):
        items=groups.get((kind,side.lower()),[])
        if len(items)!=len(roles):return False
        items=sorted(items,key=lambda bone:len(bone.parent_recursive))
        if parent and matched[parent] not in items[0].parent_recursive:return False
        if any(b.parent!=a for a,b in zip(items,items[1:])):return False
        for role,bone in zip(roles,items):
            matched[role+("."+side if side else "")]=bone
        return True
    if not chain("torso","",("hips","spine","chest"),None):return {}
    if not chain("neck","",("neck","head"),"chest"):return {}
    for side in SIDES:
        if not chain("arm",side,("upper_arm","forearm","hand"),"chest"):return {}
        if not chain("leg",side,("thigh","shin","foot","toe"),"hips"):return {}
    return {k:v.name for k,v in matched.items()}


def compact_bvh(bones,by_name):
    """Bilateral hip/abdomen chains with short side prefixes and knuckle markers."""
    schema=[("hips","hip",None),("spine","abdomen","hips"),("chest","chest","spine"),
            ("neck","neck","chest"),("head","head","neck")]
    for side in SIDES:
        for name,stem,parent in (("clavicle","collar","chest"),("upper_arm","shldr","clavicle"),
              ("forearm","forearm","upper_arm"),("hand","hand","forearm"),
              ("thigh","thigh","hips"),("shin","shin","thigh"),("foot","foot","shin")):
            schema.append((name+"."+side,side.lower()+stem,parent if parent in ("hips","chest") else parent+"."+side))
    verify={}
    for role,label,parent in schema:
        names=by_name.get(label,[])
        if len(names)!=1:return {}
        bone=bones[names[0]]
        if parent and bones[verify[parent]] not in bone.parent_recursive:return {}
        verify[role]=bone.name
    for side in SIDES:
        for name,stem in (("index1","index1"),("middle1","mid1"),("pinky1","pinky1")):
            names=by_name.get(side.lower()+stem,[])
            if len(names)==1 and bones[names[0]].parent==bones[verify["hand."+side]]:
                verify[name+"."+side]=names[0]
    return verify


class Rig:
    def __init__(self, obj, explicit=None):
        self.obj = obj
        bones = obj.data.bones
        self.names = {}
        self.ambiguous = {}
        self.lookup = aliases()
        biped, rejected = biped_candidates(bones)
        by_name = {}
        for bone in bones:
            by_name.setdefault(norm(bone.name), []).append(bone.name)
        explicit = explicit or {}
        if set(explicit) - set(self.lookup):
            raise MappingError("対応表に未定義の人体部位があります")
        for role, options in self.lookup.items():
            if role in explicit:
                if explicit[role] not in bones:
                    raise MappingError(f"{role}: 指定ボーンが見つかりません")
                self.names[role] = explicit[role]
                continue
            # Prefer deformation bones on Rigify. Treat same-priority matches as ambiguous.
            if any(b.name.startswith("DEF-") for b in bones):
                options = [name for name in options if name.startswith("DEF-")] or options
            candidates = {name for option in options for name in by_name.get(norm(option), [])}
            candidates.update(biped.get(role, ()))
            if role in rejected:
                self.ambiguous[role] = sorted(candidates | set(rejected[role])) + ["Bipedの親子関係を確認"]
                continue
            # Mixamo may have both Spine and Spine1. Select the proximal lumbar bone.
            if role == "spine" and "hips" in self.names:
                proximal = {name for name in candidates if bones[name].parent == bones[self.names["hips"]]}
                if len(proximal) == 1:
                    candidates = proximal
            if len(candidates) == 1:
                self.names[role] = candidates.pop()
            elif candidates:
                self.ambiguous[role] = sorted(candidates)
        # A compact digit name such as LeftIndex1 is meaningful only inside
        # the verified hand tree. Never borrow from an accessory or a second rig.
        self.inferred = {}
        self.suggestions = {}
        def infer(role,name,reason):
            if role not in explicit and role not in self.ambiguous:
                if role in self.names and self.names[role]!=name:
                    self.ambiguous[role]=[self.names.pop(role),name]
                    return
                self.names[role]=name
                self.inferred[role]=reason
        for role,name in humanoid_chains(bones,by_name).items():
            if role not in self.names:infer(role,name,"paired_humanoid")
        compact=compact_bvh(bones,by_name)
        for role,name in compact.items():
            infer(role,name,"bvh_chain")
        for role,name in joint_chains(bones).items():
            infer(role,name,"numbered_chain")
        for side in SIDES:
            suffix="."+side
            # Resolve upper/lower leg pairs only if the named foot and
            # pelvis agree. Preserve an explicit mapping in all cases.
            def single(key):
                hits=by_name.get(key+side.lower(),[])
                return bones[hits[0]] if len(hits)==1 else None
            thigh,shin,toe=map(single,("upperleg","lowerleg","toes"))
            foot=bones.get(self.names.get("foot"+suffix,""))
            if (thigh and shin and foot and shin.parent==thigh and foot.parent==shin and
                    self.names.get("hips") in [a.name for a in thigh.parent_recursive]):
                infer("thigh"+suffix,thigh.name,"named_chain")
                infer("shin"+suffix,shin.name,"named_chain")
                if toe and toe.parent==foot:infer("toe"+suffix,toe.name,"named_chain")
            wrist=single("wrist")
            hand=bones.get(self.names.get("hand"+suffix,""))
            if (wrist and hand and hand.parent==wrist and wrist.parent and
                    wrist.parent.name==self.names.get("forearm"+suffix) and
                    "hand"+suffix not in explicit and "hand"+suffix not in self.ambiguous):
                self.names["hand"+suffix]=wrist.name
                self.inferred["hand"+suffix]="wrist_before_hand"
        for side,word in zip(SIDES,("left","right")):
            if compact:continue  # Finger markers in this family are not recorded phalanges.
            for digit in DIGITS:
                parent = self.names.get("hand."+side)
                for n in range(1,4):
                    role = f"{digit}{n}.{side}"
                    if role not in self.names and role not in self.ambiguous and parent:
                        options = (word+digit+str(n),digit+str(n)+side.lower(),side.lower()+digit+str(n))
                        hits = sorted({v for key in options for v in by_name.get(key,())
                                       if bones[v].parent == bones[parent] and bones[v].length>1e-7})
                        if len(hits)==1:
                            self.names[role] = hits[0]
                            self.inferred[role] = "digit_chain"
                        elif hits:
                            self.ambiguous[role] = hits
                    parent = self.names.get(role)
            # An unlabelled link is a suggestion only. A sole intermediate
            # deform bone can be a twist helper, even with plausible geometry.
            for a,b,c in (("thigh","shin","foot"),("upper_arm","forearm","hand")):
                first,mid,last = (key+"."+side for key in (a,b,c))
                if first in self.names and last in self.names and mid not in self.names:
                    start = bones[self.names[first]]
                    end = bones[self.names[last]]
                    if start in end.parent_recursive:
                        chain = list(end.parent_recursive)
                        self.suggestions[mid] = [bone.name for bone in chain[:chain.index(start)]
                                                 if bone.use_deform and bone.length>1e-7]
        if len(set(self.names.values())) != len(self.names):
            raise MappingError("同じボーンが複数の部位に対応しています。明示対応表を確認してください")
        if "chest" not in self.names and "spine" in self.names:
            candidates=by_name.get("spine02",[])
            if len(candidates)==1:
                middle=bones[candidates[0]]
                if (bones[self.names["spine"]] in middle.parent_recursive and
                        all(k in self.names and middle in bones[self.names[k]].parent_recursive
                            for k in ("head","upper_arm.L","upper_arm.R"))):
                    infer("chest",middle.name,"branch_spine")
        self.helper = [b.name for b in bones if any(x in b.name.lower() for x in ("twist", "helper", "mch-", "_ik", ".ik"))]
        self.constraints = [p.name for p in obj.pose.bones if any(not c.mute and c.influence for c in p.constraints)]
        self.rest = {b.name: b.head_local.copy() for b in bones}
        self.rot = {b.name: b.matrix_local.to_quaternion() for b in bones}
        self.parents = {b.name: b.parent.name if b.parent else None for b in bones}
        self.rel = {}
        self.offset = {}
        for name, parent in self.parents.items():
            inv = self.rot[parent].inverted() if parent else IDENTITY
            self.rel[name] = inv @ self.rot[name]
            self.offset[name] = inv @ (self.rest[name] - self.rest[parent]) if parent else self.rest[name]
        for side in SIDES:
            for chain in (("upper_arm","forearm","hand"), ("thigh","shin","foot"), *((d+"1",d+"2",d+"3") for d in DIGITS)):
                for par, child in zip(chain, chain[1:]):
                    a, b = self.names.get(par+"."+side), self.names.get(child+"."+side)
                    if a and b and bones[a] not in bones[b].parent_recursive:
                        self.ambiguous[child+"."+side] = [b, "親子関係を確認"]
                        del self.names[child+"."+side]
        self.calibrated = False
        anchors=("hips","head","thigh.L","thigh.R")
        if all(k in self.names for k in anchors):
            axis=self.point("head")-self.point("hips")
            span=self.point("thigh.L")-self.point("thigh.R")
            check_up=Vector((0,0,1)) if axis.normalized().z>.95 else axis.normalized()
            if axis.length<1e-7 or project(span,check_up).length<1e-7:
                self.ambiguous["hips"]=[self.names["hips"],"体軸と左右の脚の位置を確認"]
        if all(k in self.names and k not in self.ambiguous for k in anchors):
            # Ground-relative vertical for upright rigs. Maps a rotated object back to its
            # own rest frame while retaining a character's neutral neck/pelvis offset.
            rest_up = unit(self.point("head") - self.point("hips"))
            self.up = Vector((0,0,1)) if rest_up.dot(Vector((0,0,1)))>.95 else rest_up
            self.left = unit(project(self.point("thigh.L")-self.point("thigh.R"),self.up))
            self.front = unit(self.left.cross(self.up))
            self.up = unit(self.front.cross(self.left))
            self.height = max(0.001, (self.point("head") - self.point("foot.L")).dot(self.up) * 1.13) if "foot.L" in self.names else (self.point("head")-self.point("hips")).length * 2.8
            self.calibrated = True
        # Resolve bilateral toe variants only with a direct, forward foot link.
        # A toe end, accessory or a single matching name is not sufficient.
        if self.calibrated and all("foot."+s in self.names and "toe."+s not in self.names
                                   and "toe."+s not in self.ambiguous for s in SIDES):
            pair={}
            for s,word in zip(SIDES,("Left","Right")):
                toe_labels=(word+"Toes",word+"Toe","J_Bip_"+s+"_ToeBase",
                         "J_Bip_"+s+"_Toes","ToeBase_"+s,"Toes_"+s)
                hits={n for label in toe_labels for n in by_name.get(norm(label),())}
                if len(hits)!=1:break
                tip=bones[hits.pop()]
                foot=bones[self.names["foot."+s]]
                v=tip.head_local-foot.head_local
                if (tip.parent!=foot or tip.name in self.names.values() or tip.length<1.e-7 or
                        v.dot(self.front)<=.15*v.length or v.length<1.e-6):break
                pair["toe."+s]=tip.name
            if len(pair)==2:
                for role,name in pair.items():infer(role,name,"paired_toe_base")
        # Compare anatomical sides in the rest frame only. Crossing the arms
        # in a performance must never change the mapping.
        if self.calibrated and all("upper_arm."+s in self.names for s in SIDES):
            span=self.point("upper_arm.L")-self.point("upper_arm.R")
            if span.dot(self.left)<=1e-7:
                for side in SIDES:
                    role="upper_arm."+side
                    self.ambiguous[role]=[self.names[role],"上腕と太ももの左右が一致しません。初期姿勢と対応表を確認"]
        for side,other in (("L","R"),("R","L")):
            for base,tip in (("clavicle","upper_arm"),("foot","toe"),*(("hand",d+"1") for d in DIGITS)):
                role=tip+"."+side
                opposite=self.names.get(base+"."+other)
                if opposite and role in self.names and bones[opposite] in bones[self.names[role]].parent_recursive:
                    self.ambiguous[role]=[self.names[role],"反対側の骨 "+opposite+" に接続。左右と親子関係を確認"]
        from legs import for_rig, leg_axes, stored_profile
        self.leg_profile = for_rig(stored_profile(obj),self)
        self.leg_axes = leg_axes(self) if self.calibrated else {}

    def require(self, roles=()):
        missing = sorted(set(roles) - self.names.keys())
        if not self.calibrated or missing or self.ambiguous:
            raise MappingError(f"骨格の対応を確認してください。必要部位 {missing}、未確定 {self.ambiguous}。mapの結果を使い --mapping で指定します")

    def point(self, role):
        return self.rest[self.names[role]]

    def vec(self, x, y, z):
        return self.left*x + self.front*y + self.up*z

    def palm_reference(self, side):
        """Identify a usable palm plane. A ring landmark is never mapped to a missing pinky."""
        suffix="."+side
        if not all(k+suffix in self.names for k in ("hand","index1","middle1")):return None
        outer="pinky1"
        if outer+suffix not in self.names:
            if "ring1"+suffix not in self.names or any("pinky"+str(n)+suffix in self.names for n in (2,3)):
                return None
            outer="ring1"
        def point(role):return self.point(role+suffix)
        axis=point("middle1")-point("hand")
        if axis.length<1e-7:return None
        span=project(point("index1")-point(outer),axis.normalized())
        if span.length<1e-7:return None
        if outer=="ring1":
            # Use this reference for inspection only. Require a hand subtree and
            # contiguous, separated knuckles with the middle between its neighbours.
            hand=self.obj.data.bones[self.names["hand"+suffix]]
            for d in ("index1","middle1","ring1"):
                if hand not in self.obj.data.bones[self.names[d+suffix]].parent_recursive:return None
            u=(point("middle1")-point(outer)).dot(span)/span.length_squared
            if not .05<u<.95 or span.length<.05*axis.length:return None
        return outer

    def palm_axes(self, side):
        outer=self.palm_reference(side)
        if not outer:raise MappingError(side+" の手掌の向きを決める標点が不足しています")
        wrist = self.point("hand."+side)
        long = unit(self.point("middle1."+side) - wrist)
        radial = unit(project(self.point("index1."+side) - self.point(outer+"."+side), long))
        normal = long.cross(radial) * (1 if side == "L" else -1)
        return long, normal, radial

    def summary(self,body_type="auto"):
        from body_profile import measure
        return {"armature": self.obj.name, "mapped": self.names, "ambiguous": self.ambiguous,
                "chain_matches":self.inferred,"confirm_before_use":self.suggestions,
                "body_profile":measure(self,body_type),
                "leg_profile":self.leg_profile["label"] if self.leg_profile else None,
                "leg_axes":sorted(f"{j}.{s}" for j,s in self.leg_axes),
                "missing": sorted(self.lookup.keys()-self.names.keys()), "helper_bones": self.helper,
                "controlled_bones": self.constraints, "calibrated": self.calibrated,
                "rest": {k: {"head": list(self.point(k)), "orientation_wxyz": list(self.rot[v]),
                             "length": self.obj.data.bones[v].length,"parent":self.parents[v],
                             "rotation_mode":self.obj.pose.bones[v].rotation_mode,
                             "axes_armature":[list(axis) for axis in self.rot[v].to_matrix().col]} for k,v in self.names.items()},
                "object_to_world": [list(row) for row in self.obj.matrix_world]}


class Pose:
    """Local rotations plus bone-local translations, with a cached FK chain."""
    def __init__(self, rig):
        self.rig = rig
        self.q = {}
        self.loc = {}
        self.cache = {}

    def transform(self, name):
        if name not in self.cache:
            r = self.rig
            par = r.parents[name]
            pos, ori = self.transform(par) if par else (ZERO, IDENTITY)
            base = ori @ r.rel[name]
            self.cache[name] = (pos + ori @ r.offset[name] + base @ self.loc.get(name,ZERO),
                                base @ self.q.get(name, IDENTITY))
        return self.cache[name]

    def point(self, role):
        return self.transform(self.rig.names[role])[0]

    def delta(self, role):
        n = self.rig.names[role]
        return self.transform(n)[1] @ self.rig.rot[n].inverted()

    def parent_delta(self, role):
        n = self.rig.parents[self.rig.names[role]]
        return self.transform(n)[1] @ self.rig.rot[n].inverted() if n else IDENTITY.copy()

    def set_delta(self, role, world_delta):
        r = self.rig
        n = r.names[role]
        self.q[n] = (self.parent_delta(role) @ r.rot[n]).inverted() @ world_delta @ r.rot[n]
        self.cache.clear()

    def joint(self, role, rest_axis, degrees):
        self.set_delta(role, self.parent_delta(role) @ rotate(rest_axis, degrees))

    def offset_hips(self, vec):
        name = self.rig.names["hips"]
        self.loc[name] = (self.parent_delta("hips") @ self.rig.rot[name]).inverted() @ vec
        self.cache.clear()


def solve_limb(pose, roles, target, pole, rest_bend):
    """Two measured links. Pole is a direction in armature space; clamp unreachable requests."""
    a, b, c = roles
    r = pose.rig
    o = pose.point(a)
    d1, d2 = r.point(b)-r.point(a), r.point(c)-r.point(b)
    u, v = d1.length, d2.length
    line = target-o
    direction = unit(line) if line.length > 1e-6 else unit(d1)
    distance = clamp(line.length, abs(u-v)+0.00001, u+v-0.00001)
    side = project(pole, direction)
    if side.length < 1e-5:
        side = project(r.left if abs(direction.dot(r.left)) < .9 else r.up, direction)
    along = (u*u - v*v + distance*distance)/(2*distance)
    mid = o + direction*along + unit(side)*math.sqrt(max(0,u*u-along*along))
    end = o + direction*distance
    first, second = mid-o, end-mid
    orient = alignment(d1, rest_bend, first, second)
    pose.set_delta(a, orient)
    parent = pose.parent_delta(b)
    pose.set_delta(b, (parent @ d2).rotation_difference(second) @ parent)
    return (target-end).length
