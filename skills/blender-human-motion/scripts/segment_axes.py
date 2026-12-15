"""Read-only mechanical coordinates for an explicitly selected FK rig.

The rest shaft, not the bone's local Y, is the line between joint centres.
Parallel reference directions are projected into each transverse plane.
This does not infer femoral version, tibial torsion or a person's neutral pose.
"""
import math
from rig import SIDES,alignment,project
from legs import components,posture_limits

# Numerical acceptance for rigid transforms and transported joint centres.
RIGID_EPS=2.e-5
FORWARD_EPS=.01


def conformal(m,unit_scale=False):
    a=m.to_3x3()
    if not all(math.isfinite(v) for row in a for v in row) or a.determinant()<=0:
        return False
    cols=list(a.col)
    scale=sum(x.length for x in cols)/3
    if scale<1.e-8 or unit_scale and abs(scale-1)>RIGID_EPS:
        return False
    return (all(abs(x.length/scale-1)<=RIGID_EPS for x in cols)
            and all(abs(cols[i].dot(cols[j]))<=RIGID_EPS*scale*scale
                    for i,j in ((0,1),(1,2),(2,0))))


class Segments:
    def __init__(self,r):
        self.r=r
        self.frames={}
        self.ranges={}
        self.axes={}
        self.lengths={}
        self.shaft_only={}
        self.invalid={}
        for s in SIDES:
            for name,child in (("thigh","shin"),("shin","foot")):
                role,end=name+"."+s,child+"."+s
                if role not in r.names or end not in r.names:
                    self.invalid[role]="missing_segment"
                    continue
                v=r.point(end)-r.point(role)
                if (not all(math.isfinite(x) for x in v) or v.length<=1.e-6
                    or project(r.front,v.normalized()).length<FORWARD_EPS):
                    self.invalid[role]="singular_rest"
                    continue
                axis=alignment(-r.up,r.front,v,r.front)
                self.axes[role]=(end,v,axis)
                self.frames[role]={"end":end,"rest_vector":list(v),
                                   "front":list(axis@r.front)}
        self.world_valid=False

    def at(self,ob):
        self.bones=ob.pose.bones
        self.world_valid=conformal(ob.matrix_world)

    def _pose(self,p,role):
        r=self.r
        if role in self.invalid:
            return None,self.invalid[role]
        bone=self.bones[r.names[role]]
        if not self.world_valid or not conformal(bone.matrix,True) and role=="hips":
            return None,"nonrigid_transform"
        if role=="hips":
            return p.delta(role).normalized(),None
        end,v,axis=self.axes[role]
        # Map bind vectors into the evaluated pose *before* normalizing.
        # The two transverse directions must be rigid even for axial stretch.
        transform=bone.matrix.to_3x3() @ bone.bone.matrix_local.to_3x3().inverted()
        offset=p.point(end)-p.point(role)
        if (not all(math.isfinite(x) for x in offset) or offset.length<=1.e-6 or
                (offset-transform@v).length > RIGID_EPS*v.length):
            return None,"nonrigid_segment"
        length=offset.length/v.length
        entry=self.lengths.setdefault(role,dict(min_ratio=length,max_ratio=length,stretched=0))
        entry.update(min_ratio=min(entry["min_ratio"],length),max_ratio=max(entry["max_ratio"],length),
                     stretched=entry["stretched"]+int(abs(length-1.)>RIGID_EPS))
        front=transform@(axis@r.front)
        lateral=transform@(axis@r.left)
        shaft=offset.normalized()
        det=transform.determinant()
        if (not all(math.isfinite(x) for x in (*front,*lateral,det)) or det<=1.e-8):
            return None,"nonrigid_transform"
        if max(abs(front.length-1),abs(lateral.length-1),abs(lateral.dot(front)),
               abs(front.dot(shaft)),abs(lateral.dot(shaft)))>RIGID_EPS:
            # A verified knee-to-ankle ray is still available. Do not extract
            # a twist from shear, or use a sheared femur as a proximal frame.
            return None,("shaft_only" if role.startswith("shin.") else "nonrigid_transform")
        return alignment(-r.up,r.front,shaft,front),None

    def readings(self,p,s):
        r=self.r
        sign=1 if s=="L" else -1
        prox,prev=self._pose(p,"hips")
        for joint,role in (("hip","thigh."+s),("knee","shin."+s)):
            dist,error=self._pose(p,role)
            why=prev or error
            if (joint,s) not in r.leg_axes:
                why="missing_segment"
            if why=="shaft_only":
                ray=prox.inverted()@(p.point("foot."+s)-p.point(role)).normalized()
                along=ray.dot(-r.up)
                bend=ray.dot(-r.front)
                plane=math.hypot(along,bend)
                flex=math.degrees(math.atan2(bend,along)) if plane>1.e-6 else None
                frontal=math.degrees(math.atan2(ray.dot(r.left)*sign,plane))
                _,checks=posture_limits(r,joint,s,(flex,frontal,None),mechanical=True)
                checks["knee_internal_rotation"]=(None,None,None,None,"nonrigid_transform")
                self.shaft_only[role]=self.shaft_only.get(role,0)+1
                yield joint,flex,checks
            elif why:
                keys=(("hip_abduction","hip_internal_rotation") if joint=="hip"
                      else ("knee_internal_rotation","knee_valgus"))
                yield joint,None,{k:(None,None,None,None,why) for k in keys}
            else:
                current=(prox.inverted()@dist).normalized()
                raw=components(current,-r.up,r.front if joint=="hip" else -r.front,r.left*sign,s)
                yield (joint,*posture_limits(r,joint,s,raw,mechanical=True))
            prox,prev=dist,error

    def observe(self,role,value):
        if value is None:
            return
        a=self.ranges.setdefault(role,{"min_deg":value,"max_deg":value,"samples":0})
        a.update(min_deg=min(a["min_deg"],value),max_deg=max(a["max_deg"],value),samples=a["samples"]+1)

    def summary(self):
        return {"basis":"rest_segments","neutral_measured":False,"inspection_only":True,
                "front":list(self.r.front),"up":list(self.r.up),"segments":self.frames,
                "flexion":self.ranges,"segment_length":self.lengths,"shaft_only":self.shaft_only,"rigid_epsilon":RIGID_EPS,"projection_min":FORWARD_EPS,
                "scope":"骨格の前方を各節に投影した機械的な軸で比較。本人の中立回旋・筋力は未測定。補正には使用しません"}
