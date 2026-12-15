"""Read-only deformation diagnostics in rest-relative segment coordinates.

The thresholds below are conservative screening heuristics for animation.
They are not anatomical limits or a claim of visual approval.
"""
import numpy as np
from collections import Counter
from contact import transform, coords

RULES = {
    "section_loss": ("胴の断面が局所的に薄くなった", "腕と鎖骨から胴へのウェイト、平滑化、ひねりを比較"),
    "back_inset": ("背面が周囲に対して局所的にへこんだ", "肩の下から腰までの輪郭とウェイトを背面と横から確認"),
    "section_outside": ("基準姿勢で内側にあるボーン起点が胴の表面を越えた", "皮膚と骨の対応、衣装、脇の変形を確認"),
    "limb_flatten": ("腕または脚の断面のつぶれ", "関節のひねり、衣装、曲げた側の表面とウェイトを確認"),
    "flank_spread": ("挙腕時に脇腹の輪郭が外へ広がった","上腕の影響範囲と元の体型を背面・斜めから比較"),
    "arm_offset": ("上腕の中ほどで骨から皮膚が大きくずれた", "鎖骨への影響を減らし、上腕の皮膚と肘の軌道を確認"),
}

# Relative to the same character's rest skin. Independent of motion names.
DEPTH_LOSS = .25
REAR_LOSS = .25
GROOVE = .085
LIMB_LOSS = .48
ARM_OFFSET = .25


def _cut(q, faces):
    """Directed horizontal section. Ignore coplanar triangles, use a half-open cut."""
    z = q[:, 2]
    side = (z > 0)[faces]
    cross = side.any(1) & ~side.all(1)
    ids = faces[cross]
    if len(ids) < 3:
        return
    up = side[cross]
    start = np.arange(len(ids))
    nxt = up[:, (1, 2, 0)]
    ia = np.argmax(up & ~nxt, axis=1)
    ib = np.argmax(~up & nxt, axis=1)

    def edge(i):
        a = ids[start, i]
        b = ids[start, (i + 1) % 3]
        t = z[a] / (z[a] - z[b])
        # Pair by mesh edge identity. A small net vector alone can also be
        # produced by several disconnected rings or two cancelling gaps.
        return q[a, :2] + (q[b, :2] - q[a, :2]) * t[:, None], np.minimum(a,b)*np.int64(len(q))+np.maximum(a,b)
    (a,start_ids),(b,end_ids) = edge(ia),edge(ib)
    return a,b,start_ids,end_ids


def _ring(a,b,starts,ends):
    """Follow the contour of the two depth readings. Reject branched cuts."""
    cross = np.flatnonzero((a[:,0]>0)!=(b[:,0]>0))
    if len(cross)!=2:return
    follow = dict(zip(starts.tolist(),range(len(starts))))
    if len(follow)!=len(starts) or len(set(ends.tolist()))!=len(ends):return
    first = int(starts[cross[0]])
    key,ring = first,[]
    while key in follow:
        i = follow.pop(key)
        ring.append(i)
        key = int(ends[i])
    if key==first and int(cross[1]) in ring:
        return ring


def _span(a, b, axis=0, offset=0.):
    left, right = a[:, axis] - offset, b[:, axis] - offset
    cut = (left > 0) != (right > 0)
    if cut.sum() != 2:
        return
    v = a[cut, 1-axis]
    end = b[cut, 1-axis]
    h = v + (end - v) * (left[cut] / (left[cut] - right[cut]))
    if not np.isfinite(h).all() or abs(h[1] - h[0]) < 1.e-8:
        return
    return float(min(h)), float(max(h))


class Section:
    def __init__(self, name, role, origin, axes, radius, points, faces):
        self.name, self.role = name, role
        self.origin, self.axes = origin, axes
        self.limb = '.' in role
        local = (points-origin) @ axes
        # Follow the original material band, even when a hand or cloth passes in front.
        near = (np.abs(local[:, 2]) < radius) & (np.max(np.abs(local[:, :2]),axis=1) < radius*1.34)
        self.ids, self.faces = np.unique(faces[near[faces].any(1)], return_inverse=True)
        self.faces = self.faces.reshape(-1, 3)
        self.rest = self.read(local[self.ids])
        self.count = self.width_count = self.area_count = 0
        self.minimum = self.lowest_back = None
        self.reasons = Counter()
        self.intervals = []
        self.previous = None
        self.gaps = []
        self.last_gap = False

    def read(self, q):
        section = _cut(q, self.faces)
        if section is None:
            return
        a, b, starts, ends = section
        depth = _span(a, b)
        if depth is None:
            return
        ring = _ring(a,b,starts,ends)
        width = area = None
        if ring:
            a,b = a[ring],b[ring]
            width = _span(a,b,1)
            if width:
                area = abs(float((a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()))*.5
        return (depth[1]-depth[0], depth[1], depth[0],
                width[1]-width[0] if width else None, area)

    def record(self, f, observed, scale):
        if observed is None:
            if not self.last_gap:self.gaps.append([f,f])
            self.last_gap = True
            self.gaps[-1][1] = f
            self.reasons["断面の交点を2点に特定できない"] += 1
            self.previous = None
            return
        self.last_gap = False
        self.count += 1
        depth, back, front, width, area = observed
        baseline = self.rest[0]
        loss = 1.-depth/baseline
        rear = (self.rest[1]-back)/baseline
        narrow = None
        if width and self.rest[3]:
            narrow = 1.-width/self.rest[3]
            self.width_count += 1
        area_loss = None
        if area and self.rest[4]:
            self.area_count += 1
            area_loss = 1.-area/self.rest[4]
        row = dict(frame=round(f,6), thickness_mm=round(scale*depth,4),
                   rear_mm=round(scale*back,4), front_mm=round(scale*front,4),
                   loss_pct=round(loss*100,4), rear_loss_pct=round(rear*100,4))
        if width: row["width_mm"] = round(scale*width,4)
        if area: row["area_mm2"] = round(scale*scale*area,3)
        if self.minimum is None or self.minimum["thickness_mm"] > row["thickness_mm"]:
            self.minimum = row
        if self.lowest_back is None or self.lowest_back["rear_mm"] > row["rear_mm"]:
            self.lowest_back = row
        outside = max(0., -back, front)
        if outside > 0:
            if self.previous is None:
                self.intervals.append([f, f])
            self.intervals[-1][1] = f
            self.previous = f
        else:
            self.previous = None
        return loss, rear, narrow, area_loss, outside, row

    def summary(self, scale):
        return dict(role=self.role, observations=self.count, width_samples=self.width_count,
                    closed_area_samples=self.area_count, skipped=dict(self.reasons), gaps=self.gaps,
                    rest_mm=round(self.rest[0]*scale,4), rest_rear_mm=round(self.rest[1]*scale,4),
                    thinnest=self.minimum, lowest_back=self.lowest_back, outside_intervals=self.intervals)


def _basis(axis, left):
    up = axis / np.linalg.norm(axis)
    back = np.cross(up, left)
    if np.linalg.norm(back) < 1.e-4:
        return
    back /= np.linalg.norm(back)
    return np.column_stack((np.cross(back, up), back, up))


class Surface:
    """Bind probes only if a neutral section encloses the assigned skeleton."""
    def __init__(self, r, obj, limbs=True):
        self.sections = {}
        self.name = obj.name
        self.omitted = {}
        self.r = r
        self.mesh = obj
        self.trace = []
        self.auto = bool(r.obj.get("hm_auto_rig"))
        self.reason = None
        self.bands = {}
        self.offsets = {}
        self.sides = {}
        self.flank = {}
        self.flank_stats = {}
        if obj.hide_render or obj.hide_viewport or not len(obj.data.polygons):
            self.reason = "非表示または面なし"
            return
        if not all(a in r.names for a in ("hips","spine","chest","neck","thigh.L","thigh.R")):
            self.reason = "体幹の骨の対応不足"
            return
        if not hasattr(r,'up') or not hasattr(r,'left'):
            self.reason = "前後軸が不明"
            return
        scales = r.obj.matrix_world.to_scale()
        if min(scales)<=0 or max(scales)-min(scales)>1.e-4*max(scales):
            self.reason = "骨格の縮尺が不均一または不明"
            return
        weights = {g.index for g in obj.vertex_groups if g.name in {
            r.names[t] for t in ("hips","spine","chest","neck")}}
        if not weights:
            self.reason = "胴のウェイトなし"
            return
        data = obj.data
        data.calc_loop_triangles()
        faces = np.empty(len(data.loop_triangles)*3,dtype=np.int32)
        data.loop_triangles.foreach_get("vertices",faces)
        faces = faces.reshape(-1,3)
        points = transform(r.obj.matrix_world.inverted() @ obj.matrix_world,coords(data))
        pos = lambda role: np.array(r.point(role), dtype=np.float64)
        left = np.array(r.left)
        axes = _basis(np.array(r.up), left)
        if axes is None:
            self.reason = "前後軸が不明"
            return
        h = float(np.linalg.norm(pos("neck")-pos("hips")))
        if h < 1.e-6:
            self.reason = "体幹の長さが不明"
            return
        self.rest_pose = {}
        def add(key, role, center, frame, radius, material=faces):
            s = Section(key,role,center,frame,radius,points,material)
            v = s.rest
            if not v or not (v[2] < -.04*v[0] and v[1] > .04*v[0]) or v[0] < .012*h:
                self.omitted[key] = "中立時に骨を挟む表裏の面を特定できない"
                return
            self.sections[key] = s
            self.rest_pose[role] = r.obj.data.bones[r.names[role]].matrix_local.copy()
        chest = pos("chest")
        add("chest","chest",chest,axes,h*.48)
        if "chest" not in self.sections:
            self.reason = "中立時の胸の断面が不明"
            return
        from flank import patches
        self.sides = patches(r,points)
        for side in self.sides:
            self.flank_stats[side] = dict(observations=0, raised=0, peak=None)
        add("upper","chest",chest+(pos("neck")-chest)*.39,axes,h*.46)
        add("lower","spine",chest+(pos("spine")-chest)*.33,axes,h*.48)
        add("waist","spine",chest+(pos("spine")-chest)*.70,axes,h*.49)
        add("pelvis","hips",pos("hips"),axes,h*.46)
        if limbs:
            # A nearby arm or opposite leg must not join the limb's section.
            # Pick a material region at rest, never by current pose.
            deform = {g.index for g in obj.vertex_groups if g.name in r.parents}
            owner = np.array([max(((g.weight,g.group) for g in v.groups if g.group in deform),
                                  default=(0.,-1))[1] for v in data.vertices])
            for side in (".L",".R"):
                for root, tip, t in (("upper_arm","forearm",.70),("forearm","hand",.30),
                                     ("thigh","shin",.70),("shin","foot",.30)):
                    key = root+side
                    if key not in r.names or tip+side not in r.names:
                        self.omitted[key] = "骨の対応不足"
                        continue
                    a = pos(key)
                    axis = pos(tip+side)-a
                    if np.linalg.norm(axis) < 1.e-5:
                        self.omitted[key] = "節長が不明"
                        continue
                    frame = _basis(axis,left)
                    if frame is None:frame = _basis(axis,np.array(r.up))
                    if frame is not None:
                        names = ("upper_arm","forearm","hand") if root in ("upper_arm","forearm") else ("thigh","shin","foot")
                        bones = {r.names.get(n+side) for n in names}
                        group = [g.index for g in obj.vertex_groups if g.name in bones]
                        mask = np.isin(owner,group)
                        material = faces[mask[faces].any(1)]
                        add(key,key,a+t*axis,frame,np.linalg.norm(axis)*.39,material)
                        if root=="upper_arm" and self.auto:
                            n = np.linalg.norm(axis)
                            u = (points-a)@axis/(n*n)
                            radial = np.linalg.norm(points-a-u[:,None]*axis,axis=1)
                            # Based on rest coordinates only so reweighting cannot change the sample.
                            ids = np.flatnonzero((abs(u-.57)<.09)&(radial<.27*n)&
                                 ((points-a)@left*(1 if side==".L" else -1)>-.035*n))
                            if len(ids)>=6:
                                self.bands[key] = (ids,points[ids].mean(0),n)
                                self.rest_pose[key] = r.obj.data.bones[r.names[key]].matrix_local.copy()

    def measure(self, arm, mesh_world, points):
        local = transform(arm.matrix_world.inverted_safe()@mesh_world,points)
        inverse = {}
        for role, rest in self.rest_pose.items():
            pose = arm.pose.bones[self.r.names[role]].matrix
            inverse[role] = rest @ pose.inverted_safe()
        for side,(ids,rank,ref,origin,axis,h,_) in self.sides.items():
            inv = inverse["chest"]
            elbow = inv @ arm.pose.bones[self.r.names["forearm."+side]].head
            height = float((np.array(elbow)-origin) @ np.array(self.r.up)/h)
            band = (transform(inv,local[ids])-origin) @ axis
            extent = float(np.partition(band,rank)[rank])
            self.flank[side] = (extent/ref-1.,height,extent,ref)
        for key,(ids,center,n) in self.bands.items():
            sample = transform(inverse[key],local[ids].mean(0))
            self.offsets[key] = float(np.linalg.norm(sample-center)/n)
        out = {}
        for key, section in self.sections.items():
            p = transform(inverse[section.role],local[section.ids])
            out[key] = section.read((p-section.origin) @ section.axes)
        return out

    def observe(self, arm, mesh_world, pts, metres, f, audit):
        values = self.measure(arm,mesh_world,pts)
        scale = 1000.*metres*(arm.matrix_world.to_3x3() @ (-self.r.front)).length
        self.scale = scale
        from flank import LIMIT
        for side,(growth,height,extent,ref) in self.flank.items():
            stat = self.flank_stats[side]
            stat["observations"] += 1
            stat["vertices"] = len(self.sides[side][0])
            stat["reference_mm"] = round(ref*scale,4)
            if height <= .78:
                continue
            stat["raised"] += 1
            row = dict(frame=round(f,6),extent_mm=round(extent*scale,4),growth_pct=round(100*growth,4))
            if stat["peak"] is None or row["growth_pct"]>stat["peak"]["growth_pct"]:
                stat["peak"] = row
            audit.record("flank_spread",f,"upper_arm."+side,max(0.,100.*growth),100.*LIMIT,"%",
                         component="flank."+side,mesh=self.name,reference_mm=stat["reference_mm"],
                         extent_mm=row["extent_mm"],elbow_height=round(height,6))
        for key,value in self.offsets.items():
            audit.record("arm_offset",f,key,100.*value,100.*ARM_OFFSET,"%",component=key,mesh=self.name)
        stats = {}
        for key, s in self.sections.items():
            row = s.record(f,values[key],scale)
            if row is None:continue
            stats[key] = row
            loss, rear, narrow, area_loss, outside, details = row
            def emit(code,value,limit,unit):
                audit.record(code,f,s.role,value,limit,unit,component=key,mesh=self.name,
                             reference_mm=round(s.rest[0]*scale,4),**{k:v for k,v in details.items() if k!="frame"})
            if s.limb:
                if narrow is not None and area_loss is not None:
                    emit("limb_flatten",100*max(0.,min(max(loss,narrow),area_loss)),100*LIMB_LOSS,"%")
                continue
            if key in ("chest","lower","waist","pelvis"):
                emit("section_loss",max(0.,100*loss),100*DEPTH_LOSS,"%")
            if key=="chest":
                emit("section_outside",scale*outside,0.,"mm")
        if "chest" in stats:
            c = stats["chest"]
            if "upper" in stats and "lower" in stats:
                local = c[1]-.5*(stats["upper"][1]+stats["lower"][1])
                value = max(0.,min(c[1]/REAR_LOSS,local/GROOVE))
                audit.record("back_inset",f,"chest",value,1.,"ratio",component="chest",
                             rear_loss_pct=round(c[1]*100,4),relative_inset_pct=round(local*100,4),mesh=self.name)
            if len(self.trace)<12001:
                self.trace.append([round(f,5),c[-1]["thickness_mm"],c[-1]["rear_mm"]])

    def result(self, count):
        return dict(mesh=self.name,reference="rest_skin",expected=count,
                    flanks=self.flank_stats,flank_omitted=[side for side in ("L","R") if side not in self.sides],
                    sections={k:v.summary(getattr(self,"scale",1.)) for k,v in self.sections.items()},
                    omitted=self.omitted, chest_trace_fields=["frame","thickness_mm","rear_mm"],
                    chest_trace=self.trace,trace_truncated=self.sections["chest"].count>len(self.trace),
                    units="mm",scope="体表の断面。衣服・意図した変形・開いた断面に注意。体積と医学的な限界は未測定")


def choose(r, objects):
    choices = []
    for obj in objects:
        probe = Surface(r,obj)
        if "chest" in probe.sections:
            choices.append(probe)
    if len(choices)==1:
        return choices[0],None
    if len(choices)>1:return None,"胸を囲む表面が複数。身体と衣装の識別が必要"
    return None,"連続した胴の断面を特定できない"


def lost(before, after):
    """Do not silently trade a clean reading for fewer samples."""
    old=before.get("body_shape",{})
    new=after.get("body_shape",{})
    result=[]
    for side,stats in old.get("flanks",{}).items():
        other=new.get("flanks",{}).get(side,{})
        if (not other or other.get("observations",0)<stats["observations"]
                or other.get("vertices")!=stats.get("vertices")
                or (stats["raised"] and not other.get("raised"))):
            result.append("脇の観測を失った "+side)
    for key,s in old.get("sections",{}).items():
        other=new.get("sections",{}).get(key,{})
        # Width and area are optional diagnostics on the trunk. Only closed
        # sections enter the flattening test on the limbs.
        checks = ("observations","closed_area_samples") if "." in key else ("observations",)
        new_gap=any(not any(x<=a and b<=y for x,y in s.get("gaps",())) for a,b in other.get("gaps",()))
        if (old.get("mesh")!=new.get("mesh") or not other or new_gap
                or any(other.get(k,0)<s[k] for k in checks)):
            result.append("断面の観測を失った "+key)
    return result
