"""A time history of every over-limit edge, separate from the per-mesh alarm."""
import numpy as np

# The cap applies to the detailed log only. All edges still participate in
# the existing inspection, comparison, interval counts and peak search.
MAX_INTERVALS = 12001
EPS = 1.e-5


class History:
    def __init__(self):
        self.first = None
        self.last_index = -1
        self.samples = 0
        self.events = []
        self.previous = {}
        self.seen = set()
        self.worse = set()
        self.started = set()
        self.count = 0
        self.flagged = 0
        self.counts = {}
        self.largest = None
        self.gaps = 0
        self.invalid = set()

    def observe(self, index, frame, edges, ratio, strain, valid, limit, rest, current, mm, area=None):
        if index != self.last_index + 1:
            self.previous.clear()
            self.gaps += 1
        self.last_index = index
        self.samples += 1
        if not valid.all():
            self.invalid.update(np.flatnonzero(~valid).tolist())
        ids = np.flatnonzero(valid & (strain > limit + EPS))
        if index == 0:
            self.first = ratio.copy()
            self.first[~valid] = np.nan
            self.started.update(map(int, ids))
        if len(ids):
            self.flagged += 1
        active = {}
        now_worse = 0
        for j in ids.tolist():
            value = float(strain[j])
            direction = "shorter" if ratio[j] < 1 else "longer"
            key = (j, direction)
            interval = self.previous.get(key)
            base = float(self.first[j]) if self.first is not None else float("nan")
            known = bool(np.isfinite(base))
            over = j in self.started
            same = (base < 1) == (ratio[j] < 1)
            increase = value - max(base, 1/max(.001, base)) if known and over and same else None
            if increase is not None and increase > EPS:
                self.worse.add(j)
                now_worse += 1
            if interval is None:
                if index == 0:
                    origin = "start"
                elif self.gaps or not known or j in self.invalid:
                    origin = "uncertain"
                elif (j, "longer" if direction == "shorter" else "shorter") in self.previous:
                    origin = "reversed"
                elif j in self.seen:
                    origin = "recurrence"
                else:
                    origin = "new"
                self.counts[origin] = self.counts.get(origin, 0) + 1
                self.seen.add(j)
                self.count += 1
                interval = dict(vertices=edges[j].tolist(), direction=direction, origin=origin,
                                start=frame, start_ratio=base if known else None, samples=0)
                if len(self.events) < MAX_INTERVALS:
                    self.events.append(interval)
            interval["end"] = frame
            interval["samples"] += 1
            if value > interval.get("peak_factor", 0):
                interval.update(peak_frame=frame, peak_factor=value, peak_ratio=float(ratio[j]),
                                rest_mm=float(rest[j])*mm, current_mm=float(current[j])*mm,
                                factor_increase_from_start=max(0.,increase) if increase is not None else None)
                if area is not None:
                    local = area(j)
                    if isinstance(local,dict):
                        interval.update(local)
                    else:
                        interval["adjacent_area_ratio"] = local
                if increase is not None and increase > EPS and (
                        self.largest is None or increase > self.largest["factor_increase_from_start"]):
                    self.largest = {k:v for k,v in interval.items() if k not in ("start","end","samples")}
            active[key] = interval
        self.previous = active
        return dict(at_start_edges=sum(j in self.started for j,_ in active),
                    later_edges=sum(j not in self.started and np.isfinite(self.first[j])
                                    for j,_ in active) if self.first is not None else None,
                    worsened_from_start=now_worse if self.first is not None else None)

    def summary(self, expected):
        return dict(measured=self.samples, expected=expected, flagged_samples=self.flagged,
                    start_observed=self.first is not None, distinct_edges=len(self.seen),
                    at_start=len(self.started) if self.first is not None else None,
                    worsened_from_start=len(self.worse) if self.first is not None else None,
                    largest_increase=self.largest, interval_counts=self.counts,
                    intervals=self.events, omitted_intervals=self.count-len(self.events))


class Neighbours:
    """Use the same material triangles around the source edge at every time."""
    def __init__(self, mesh):
        mesh.calc_loop_triangles()
        self.faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", self.faces.ravel())
        # Index triangles once by vertex. Scanning every triangle separately
        # for each over-limit edge is quadratic on badly deformed meshes.
        ids = self.faces.ravel()
        self.order = np.argsort(ids, kind="stable") // 3
        self.starts = np.r_[0,np.cumsum(np.bincount(ids,minlength=len(mesh.vertices)))]
        self.by_edge = {}

    def area(self, pair, rest, current):
        return self.shape(pair,rest,current)["adjacent_area_ratio"]

    def shape(self, pair, rest, current):
        """Do not let one expanding face hide the collapse of its neighbour.

        Dihedral angles use a common directed edge and the two opposite
        vertices. This survives rigid rotations and reversed face winding.
        A flat pair has zero bend. A single face has no dihedral.
        """
        key = tuple(pair)
        if key not in self.by_edge:
            a,b = pair
            incident = self.faces[self.order[self.starts[a]:self.starts[a+1]]]
            self.by_edge[key] = incident[(incident == b).any(axis=1)]
        faces = self.by_edge[key]
        out=dict(adjacent_faces=len(faces),adjacent_area_ratio=None,min_face_area_ratio=None,
                 rest_bend_deg=None,bend_deg=None)
        if not len(faces):return out
        a,b=pair
        other=faces[(faces!=a)&(faces!=b)]
        if len(other)!=len(faces):return out
        def surface(points):
            origin=points[a].astype(np.float64)
            n=np.cross(points[b]-origin,points[other]-origin)
            size=np.linalg.norm(n,axis=1)
            angle=None
            if len(size)==2 and min(size)>1.e-18:
                cosine=-n[0].dot(n[1])/(size[0]*size[1])
                angle=float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))
            return size,angle
        base,out["rest_bend_deg"]=surface(rest)
        actual,out["bend_deg"]=surface(current)
        if base.sum()>1.e-18:out["adjacent_area_ratio"]=float(actual.sum()/base.sum())
        if min(base)>1.e-18:out["min_face_area_ratio"]=float(min(actual/base))
        return out


class Intersections:
    """Track each region pair independently. Triangle counts are not depths."""
    def __init__(self):
        self.pairs = {}

    def observe(self, index, frame, code, a, b, count):
        key = (code,a,b)
        if key not in self.pairs:
            self.pairs[key] = dict(code=code, role=a, component=b, measured=0,
                                   initial_pairs=int(count) if index==0 else None,
                                   previous=-1, positive=False, intervals=[])
        item = self.pairs[key]
        runs = item["intervals"]
        adjacent = item["previous"]+1 == index
        if count:
            if not adjacent or not item["positive"]:
                origin = ("start" if index==0 else "uncertain" if item["measured"]!=index
                          else "recurrence" if runs else "new")
                runs.append(dict(start=frame, origin=origin, maximum_pairs=0, samples=0))
            row = runs[-1]
            row["samples"] += 1
            row["end"] = frame
            if count > row["maximum_pairs"]:
                row.update(maximum_pairs=int(count), peak_frame=frame)
        item["previous"] = index
        item["positive"] = bool(count)
        item["measured"] += 1
        return item["initial_pairs"], runs[-1]["origin"] if count else None

    def summary(self, expected):
        return [dict(expected=expected, **{k:v for k,v in row.items() if k not in ("previous","positive")})
                for row in self.pairs.values()]
