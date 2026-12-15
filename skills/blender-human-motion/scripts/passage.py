"""A finite walk between two planted poses on the bundled rigid-foot figures."""
import math
from copy import copy
import numpy as np
from rig import SIDES, clamp, rotate
from controls import foot_lock, synthesize
from legs import fit_generated_stance, project_leg
from phrasing import sample
from stride import ease


def landing_index(items,timings,phrases):
    """Reuse the existing stopping interval. Never eat a pause or a hand cue."""
    motions=[i["motion"] for i in items]
    if motions.count("walk")!=1:return None
    k=motions.index("walk")
    if motions[:k] not in ([],["stand"]) or motions[k+1:k+2]!=["stand"]:return None
    if any((j!=k and not phrases[j]) or item.get("contact","auto")!="auto"
           or item.get("overlay") for j,item in enumerate(items)):return None
    step,stop=timings[k:k+2]
    if step.pause or step.active<12 or stop.active<9 or not .5<=items[k]["intensity"]<=1.22:
        return None
    if step.onset is not None:
        return min(stop.active-1,math.ceil(.71*step.fps-stop.residual))
    return min(stop.active-1,round(step.fps*(.71 if items[k].get("steps")==2 else 1.05)))


def planted(r,item,phrase,index,timing):
    # Only the disposable clock advances. The real hand target stays untouched.
    proxy=copy(phrase)
    t=index/(timing.active-1)
    seconds=index/timing.fps
    if timing.onset is not None and index:
        t,_,seconds=timing.at_seconds(index)
    proxy.begin(item,t,seconds)
    p,_=synthesize(r,dict(item,_phrase=proxy),t)
    for s in SIDES:
        fit_generated_stance(p,s,False,item["style"])
        project_leg(p,s,item["style"],True)
    return p


def smooth(values,width):
    n=math.ceil(4*width)
    kernel=np.exp(-.5*(np.arange(-n,n+1)/width)**2)
    return np.convolve(np.pad(values,n,mode="edge"),kernel/kernel.sum(),mode="valid")


class Passage:
    # Times refer to the whole approach, from the last standing sample to
    # recovery on both feet. The fourth swing closes the stance, never rewinds it.
    swings={"R":((.133,.316,15.,-8.),(.554,.718,26.,-9.)),
            "L":((.353,.517,24.,-10.),(.762,.910,17.,0.))}
    def __init__(self,walk,start,end,first,last,blend):
        self.walk=walk
        r=self.r=walk.r
        self.start,self.end=start,end
        self.first,self.last=first,last
        self.duration,self.residual=last-first,0.
        self.blend=blend
        self.anchor={}
        self.short=walk.item.get("steps")==2
        if self.short:
            self.swings={"R":((.174,.469,17.,-9.),),"L":((.538,.840,23.,0.),)}
        self.origin=r.point("hips")
        self.base=start.point("hips")-self.origin
        end.offset_hips(end.point("hips")-self.origin+r.front*walk.distance)
        self.dest=end.point("hips")-self.origin
        for s in SIDES:
            name="foot."+s
            sign=1 if s=="L" else -1
            a=start.point(name)
            z=(a-self.origin).dot(r.up)
            b=self.origin+r.vec(sign*.040*r.height,walk.distance*(.647 if s=="L" else .278),z)
            self.anchor[s]=(a,end.point(name)) if self.short else (a,b,end.point(name))
        self.phase0=.5-.316/.402
        # Round the changes in forward velocity, without a path reversal.
        n=200
        time=np.linspace(0.,1.,n+1)
        progress=np.interp(time,[.072,.205,.315,.516,.718,.848,.943],
                                 [0.,.043,.147,.478,.836,.961,1.])
        if self.short:
            progress=np.interp(time,[.09,.245,.46,.72,.90],[0.,.08,.457,.892,1.])
        forward=smooth(progress,.043*n)
        self.progress=(forward-forward[0])/(forward[-1]-forward[0])
        # Height is a coupled, non-periodic constraint. Filter the joint
        # envelope and lower it smoothly wherever filtering would overreach.
        limit=np.array([self.ceiling(t) for t in time])
        arc=smooth(limit,.030*n)
        error=np.maximum(0.,arc-limit)
        margin=(np.exp(-.5*((time[:,None]-time[None,:])/.037)**2)*error).max(axis=1)
        arc-=smooth(margin,.009*n)+.00065*r.height
        # Give after contact, then recover over the planted foot.
        loads=((.469,.009),(.840,.003)) if self.short else ((.316,.006),(.517,.008),(.718,.007),(.91,.002))
        for contact,depth in loads:
            arc-=depth*r.height*np.exp(-.5*((time-contact-.031)/.029)**2)
        self.height=arc

    def foot(self,t,s):
        r=self.r
        profile=self.walk.profiles[s]
        flat=self.anchor[s][0].copy()
        pitch=0.
        swing=None
        for i,(off,on,toe,heel) in enumerate(self.swings[s]):
            u=clamp((t-off)/(on-off),0.,1.)
            through=.22*u*u*(3-2*u)+.78*ease(u,0,1)
            flat+=(self.anchor[s][i+1]-self.anchor[s][i])*through
            pitch+=toe*ease(t,off-.095,off+.028)+(heel-toe)*ease(u,.15,.89)-heel*ease(t,on,on+.067)
            if off<t<on:swing=u,toe,heel
        d,h=profile.at(math.radians(pitch))
        if swing:
            u,toe,heel=swing
            a,b=[profile.at(math.radians(v))[1] for v in (toe,heel)]
            flight=a+(b-a)*ease(u,.19,1.)
            h+=(flight-h)*ease(u,0.,.20)
            h+=.019*r.height*ease(u,0.,.39)*(1-ease(u,.39,.96))
        return flat+r.front*d+r.up*(h-profile.h[200]),rotate(r.left,pitch),swing is None

    def body(self,t,arms):
        r=self.r
        # Limit the pre-roll of the arms while the weight leaves the first foot.
        phase=self.phase0+t/.402
        if t<.189:phase+=(.189-t)**2/(2*.189*.402)
        if self.short:phase=.5+(t-.469)/.93
        p=self.walk.torso(phase)
        if arms:self.walk.arms(p,phase)
        strength=ease(t,.036,.30)*(1-ease(t,.681,.983))
        if self.short:strength=ease(t,.04,.403)*(1-ease(t,.511,.97))
        self.blend(self.start if t<.5 else self.end,p,strength)
        if arms:
            # Leave space for the thigh that starts and finishes further out
            # than in steady walking. Add clearance only as the hand passes it.
            for s,d in (("R",-1),("L",1)):
                if self.short:
                    clearance=4.4*ease(t,.047,.29)*(1-ease(t,.685,.94))
                elif s=="R":
                    clearance=5.0*ease(t,.04,.195)*(1-ease(t,.265,.40))
                    clearance+=3.5*ease(t,.55,.68)*(1-ease(t,.84,.98))
                else:
                    clearance=2.7*ease(t,.18,.32)*(1-ease(t,.43,.55))
                    clearance+=3.*ease(t,.66,.79)*(1-ease(t,.85,.98))
                role="upper_arm."+s
                p.set_delta(role,rotate(r.front,d*clearance)@p.delta(role))
        offset=self.base.lerp(self.dest,float(sample(self.progress,t)))
        # Make room over the first and last (wider) supports before toe-off.
        x=self.base.dot(r.left)
        shifts=((.012,.187,.049*r.height),(.187,.404,-.032*r.height),
                (.404,.610,.032*r.height),(.610,.816,-.047*r.height),
                (.816,.995,self.dest.dot(r.left)))
        if self.short:
            shifts=((.013,.254,.054*r.height),(.254,.678,-.055*r.height),(.678,.993,self.dest.dot(r.left)))
        for a,b,target in shifts:
            x+=(target-x)*ease(t,a,b)
        offset+=r.left*(x-offset.dot(r.left))
        p.offset_hips(offset-r.up*offset.dot(r.up))
        return p

    def ceiling(self,t):
        p=self.body(t,False)
        limits=[]
        for s in SIDES:
            line=p.point("thigh."+s)-self.foot(t,s)[0]
            z=line.dot(self.r.up)
            limits.append(math.sqrt(max(0.,self.walk.span[s]-max(0.,line.length_squared-z*z)))-z)
        return min(limits)

    def pose(self,frame):
        t=clamp((frame-self.first+self.residual)/self.duration,0.,1.)
        r=self.r
        p=self.body(t,True)
        h=float(sample(self.height,t))
        h+=(self.base.dot(r.up)-h)*(1-ease(t,0.,.123))
        h+=(self.dest.dot(r.up)-h)*ease(t,.89,1.)
        p.offset_hips(p.point("hips")-self.origin+r.up*h)
        contacts=[]
        for s in SIDES:
            goal,rotation,planted=self.foot(t,s)
            foot_lock(p,s,goal,rotation)
            if planted:contacts.append(s)
        return p,contacts
