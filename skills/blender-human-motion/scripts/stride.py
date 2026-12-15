"""Continuous gait for the two rigid-foot white figures. Distances in rig units."""
import math
import numpy as np
from rig import Pose, SIDES, rotate, clamp
from controls import foot_lock, arm, fingers
from contact import coords, transform
from performance import amount


def ease(t, a, b):
    x = clamp((t-a)/(b-a), 0, 1)
    return x*x*x*(10+x*(-15+6*x))


def soles(r):
    """Do not assume a rolling solid for a shoe, split toe, or a user's skinned rig."""
    import bpy
    if not (r.obj.get("white_figure") and r.obj.get("hm_bundled_actor")):
        return {}
    result = {}
    for side in SIDES:
        stem = "12 · Foot."+side
        # Appending the 16 gallery scenes adds Blender's numeric suffix.
        candidates = [o for o in bpy.context.scene.objects if o.type=="MESH"
                      and (o.name==stem or o.name.startswith(stem+".") and o.name[len(stem)+1:].isdigit())
                      and o.find_armature()==r.obj]
        if len(candidates)!=1:
            return {}
        foot = candidates[0]
        if foot.data.shape_keys or any(m.type!="ARMATURE" and m.show_viewport for m in foot.modifiers):
            return {}
        name = r.names["foot."+side]
        group = foot.vertex_groups.get(name)
        if not group or not all(any(g.group==group.index and g.weight>.99999 for g in v.groups)
                                for v in foot.data.vertices):
            return {}
        matrix = r.obj.matrix_world.inverted() @ foot.matrix_world
        offsets = transform(matrix,coords(foot.data))-np.array(r.point("foot."+side))
        result[side] = Roll(offsets @ np.array([r.front,r.up]).T)
    return result


class Roll:
    """Support height h(angle) and the no-slip ankle displacement integral h d(angle)."""
    def __init__(self, profile):
        self.pitch = np.radians(np.arange(-20.,40.01,.1))
        y,z = profile.T
        self.h = np.array([(y*math.sin(a)-z*math.cos(a)).max() for a in self.pitch])
        self.d = np.r_[0.,np.cumsum(.5*(self.h[1:]+self.h[:-1])*np.diff(self.pitch))]
        self.d -= self.d[200]

    def at(self, radians):
        return (float(np.interp(radians,self.pitch,self.d)),
                float(np.interp(radians,self.pitch,self.h)))

    def measured(self, p, side):
        r = p.rig
        foot = "foot."+side
        forward = p.delta(foot) @ r.front
        angle = math.atan2(-forward.dot(r.up),forward.dot(r.front))
        dist,height = self.at(angle)
        return p.point(foot)-r.front*dist-r.up*height


class Walk:
    release = .539

    def __init__(self, r, item, profiles, distance, *, loop=False):
        self.loop=loop
        self.r, self.item, self.profiles = r, item, profiles
        import acting
        self.acting=acting.directions(item)
        self.distance=distance*(self.acting["span"] if self.acting else 1.)
        # A resized mannequin keeps its original shoe length. Short legs need
        # less forward travel before push-off to keep the shin over the ankle.
        if loop and r.obj.get("hm_proportion"):
            self.distance*=min(1.,r.obj.get("hm_leg_factor",1.))
        self.width=.040
        if r.obj.get("hm_actor")=="female" and r.obj.get("white_figure"):
            # Keep the same physical hip clearance on foreshortened legs.
            self.width=.055/max(.78,r.obj.get("hm_leg_factor",1.))
        self.style = amount(item)
        self.pitch = clamp(((r.point("thigh.L")+r.point("thigh.R")-
                            r.point("upper_arm.L")-r.point("upper_arm.R"))*.5).dot(r.front)/r.height*190,-6,10)
        self.lumbar = clamp((r.point("spine")-r.point("hips")).dot(r.front)/r.height*45,0,1)
        self.span = {}
        for s in SIDES:
            a,b,c = [r.point(role+"."+s) for role in ("thigh","shin","foot")]
            l,u = (a-b).length,(b-c).length
            self.span[s] = l*l+u*u+2*l*u*math.cos(math.radians(11.+self.style*2))
        # Fit both legs together over a full cycle. A hard per-frame limit
        # creates a cusp at every transfer. Keep only low-frequency corrections
        # to the weight-bearing arc, then guarantee extension reserve globally.
        limits = np.array([self.headroom(i/160) for i in range(160)])
        frequency = np.arange(1,7)
        weights = np.exp(-.5*(.043*math.tau*frequency)**2)
        # Anticipate the support change by 2.2% of a stride. Compute the
        # safety margin on the shifted waveform, before adding any yielding.
        lead = np.exp(1j*frequency*math.tau*.022)
        self.coefficients = .80*weights*lead*np.fft.rfft(limits)[1:7]/80
        self.bias = min(x-self.rise(i/160) for i,x in enumerate(limits))-.00015*r.height

    def rise(self,t):
        return sum(x.real*math.cos(i*math.tau*t)-x.imag*math.sin(i*math.tau*t)
                   for i,x in enumerate(self.coefficients,1))

    def torso(self, t):
        r = self.r
        phase = t*math.tau
        # Transfer onto the new leg during loading. Let the unsupported hip
        # drop a little before the centre of mass reaches its lateral apex.
        weight = math.sin(phase+.10)
        pelvis = -(8.-.5*self.style)*math.cos(phase+.09)
        p = Pose(r)
        tilt=-3-14*self.lumbar
        if r.obj.get("white_figure") and r.obj.get("hm_bundled_actor") and r.obj.get("hm_actor")=="male":
            tilt = 4.0
        p.set_delta("hips",rotate(r.up,pelvis) @ rotate(r.front,2.35*math.sin(phase+.31)) @ rotate(r.left,tilt))
        p.set_delta("spine",rotate(r.left,self.pitch*.58+2) @ rotate(r.up,.21*pelvis))
        chest = 6.4*math.cos(phase-.18)
        pitch = self.pitch*1.16+10*self.lumbar+4.+.8*self.style+.5*math.cos(2*phase)
        p.set_delta("chest",rotate(r.up,chest) @ rotate(r.left,pitch) @ rotate(r.front,-1.85*weight))
        p.set_delta("neck",rotate(r.up,.45*chest) @ rotate(r.left,self.pitch*.5+3))
        p.set_delta("head",rotate(r.up,.12*chest) @ rotate(r.left,4.+.45*math.cos(2*phase)))
        for s,d in (("L",1),("R",-1)):
            role = "clavicle."+s
            carry = 1.65*math.cos(phase-.20)
            p.set_delta(role,rotate(r.up,carry-3*d) @ rotate(r.front,-d*2+.53*weight) @ p.delta(role))
        offset = r.vec(.029*weight, -.0018*math.sin(2*phase),
                       -(.011+.0008*self.style)*math.cos(2*phase-.18))*r.height
        p.offset_hips(offset+r.front*(t*self.distance))
        if self.acting:
            from acting import direct_torso
            direct_torso(p,self.acting,t)
        return p

    def foot(self, t, s):
        r = self.r
        sign = 1 if s=="L" else -1
        phase = (t+(0 if s=="L" else .5))%1
        u = clamp((phase-self.release)/(1-self.release),0,1)
        # The heel approaches the ground before the nominal step boundary.
        # On cyclic walks complete horizontal travel while airborne and keep
        # the rolling term through both contacts. Preserve the finite stop path.
        through = ease(phase,.557,.948) if self.loop else .27*u*u*(3-2*u)+.73*ease(u,0,1)
        # Start heel lift before the opposite strike. A rigid sole rolls about
        # different material points as it pitches, even during double support.
        pitch = (-11*(1-ease(phase,0,.158)) + 33*ease(phase,.316,.625)
                 -44*ease(phase,.622,.941))
        arc,h = self.profiles[s].at(math.radians(pitch))
        if phase>self.release:
            # Let the airborne foot clear the ground on a continuous arc.
            # The lowest vertex changes abruptly as the sole levels out.
            toe_h = self.profiles[s].at(math.radians(33))[1]
            heel_h = self.profiles[s].at(math.radians(-11))[1]
            flight = ease(phase,self.release,.625)
            fall = ease(phase,.625,1.)
            h = (1-flight)*h+flight*(toe_h+(heel_h-toe_h)*fall)
        lift = .025*r.height*ease(phase,self.release,.70)*(1-ease(phase,.70,.996 if self.loop else .96))
        x = (t-phase+.209+through)*self.distance+arc
        origin = r.point("hips")
        foot = r.point("foot."+s)
        height = (foot-origin).dot(r.up)+r.sole_lift+.00024*r.height+h-self.profiles[s].h[200]+lift
        return origin+r.vec(sign*self.width*r.height,x,height),rotate(r.left,pitch),phase<=self.release

    def headroom(self, t):
        p = self.torso(t)
        limits = []
        for s in SIDES:
            line = p.point("thigh."+s)-self.foot(t,s)[0]
            z = line.dot(self.r.up)
            limits.append(math.sqrt(self.span[s]-max(0,line.length_squared-z*z))-z)
        return min(limits)

    def pose(self, t):
        r = self.r
        p = self.torso(t)
        # Yield just after contact, recover over the planted foot before the
        # next push. This only uses available flexion, never extra extension.
        load = ((1+math.cos(2*math.tau*(t-.111)))*.5)**4
        p.offset_hips(p.point("hips")-r.point("hips")+r.up*(self.bias+self.rise(t)-.015*r.height*load))
        contacts = []
        for s in SIDES:
            goal,rot,planted = self.foot(t,s)
            foot_lock(p,s,goal,rot)
            if planted:
                contacts.append(s)
        self.arms(p,t)
        if self.acting:
            from acting import direct_arms
            direct_arms(p,self.acting,t)
        return p,contacts

    def arms(self,p,t):
        r = self.r
        for s in SIDES:
            # Separate the upper arm's drive, forearm follow-through and
            # hand clearance. Flex when swinging forward, open on the return.
            sign = 1 if s=="L" else -1
            phase = t*math.tau
            drive = -sign*math.cos(phase+.15)
            angle = (20+2*self.style)*drive
            lag = -sign*math.cos(phase-.253)
            def link(deg, width):
                a = math.radians(deg)
                return r.vec(sign*width,math.sin(a),-math.cos(a)).normalized()
            bend = 4.*(1-lag*lag)+2.8*lag
            upper = link(angle-7-bend,.162+.046*(1-drive*drive)+.010*self.style)
            lower = link(17+(24+2*self.style)*lag+bend,.109-.028*lag)
            a,b,c = [r.point(role+"."+s) for role in ("upper_arm","forearm","hand")]
            l,u = (a-b).length,(b-c).length
            arm(p,s,"",0,t,self.item,measured=((upper*l+lower*u)/(l+u),upper))
            fingers(p,s,"",.3+.22*lag,t)


def periodic_curves(curves, periodic=True):
    """Use identical physical slopes on the two copies of the seam, including root travel."""
    for c in curves:
        keys = c.keyframe_points
        if len(keys)<4:
            continue
        v = [k.co.copy() for k in keys]
        shift = v[-1]-v[0]
        for i,key in enumerate(keys):
            left = v[i-1] if i else v[-2]-shift if periodic else v[0]
            right = v[i+1] if i+1<len(v) else v[1]+shift if periodic else v[-1]
            slope = (right-left)/(right.x-left.x)
            key.interpolation = "BEZIER"
            key.handle_left_type = key.handle_right_type = "FREE"
            key.handle_left = v[i]-slope*((v[i].x-left.x)/3)
            key.handle_right = v[i]+slope*((right.x-v[i].x)/3)
        c.update()
