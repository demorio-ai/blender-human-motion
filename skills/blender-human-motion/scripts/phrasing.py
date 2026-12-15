"""Body time and hand goals for a stationary offer. All offsets are rig-space.
No scene state is read here. Each generation owns its clocks and contact anchors.
"""
import json
import math
from functools import lru_cache
from mathutils import Vector, Quaternion
from intent import HOME
from rig import SIDES, IDENTITY, clamp, rotate, unit
import performance
import standing


@lru_cache(maxsize=1)
def tracks():
    curves=json.loads((HOME/"motions/offer-timing.json").read_bytes())
    curves["neutral"]=tuple(Vector(row) for row in curves["neutral"])
    return curves


class Timing:
    def __init__(self, item, fps):
        self.fps=fps
        self.location=item.get("pause_at")
        self.pause=round(fps*item.get("pause_seconds",0))
        self.active=max(3,round(item["seconds"]*fps/item["speed"]*(1-item["hold"] if self.location else 1)))
        self.frames=self.active+self.pause
        self.stop={"before":0,"mid":round((self.active-1)*.46),"hold":self.active-1,None:self.active}[self.location]
        self.still=item.get("pause_mode")=="still"
        self.body_frames=self.frames-(self.pause if self.still else 0)
        self.span=self.body_frames/fps
        self.onset=None

    def indices(self, index):
        delay=min(self.pause,max(0,index-self.stop))
        return index-delay, index-delay if self.still else index

    def at_seconds(self,index):
        """Retain time between a physical cue and its first display frame."""
        elapsed=(index+self.residual)/self.fps
        paused=self.location=="hold" and elapsed>=self.moving-1.e-9
        body=min(elapsed,self.moving) if self.still else elapsed
        return clamp(elapsed/self.moving,0.,1.),paused,body


def sync_counted(items,timings):
    """Quantize event boundaries once, never round and add successive clip lengths."""
    if not any(i.get("steps") for i in items):return
    if any(q.location not in (None,"hold") for q in timings):return
    onset=0.
    for item,q in zip(items,timings):
        q.onset=onset
        q.moving=item["seconds"]/item["speed"]*(1-item["hold"] if q.location else 1)
        delay=item.get("pause_seconds",0.)
        q.span=q.moving+(0 if q.still else delay)
        tick=lambda t:math.ceil(t*q.fps-1.e-9)
        q.residual=tick(onset)-onset*q.fps
        q.frames=tick(onset+q.moving+delay)-tick(onset)
        q.active=tick(onset+q.moving)-tick(onset)
        if q.active<3:raise ValueError("指定された時間に対してコマ数が不足しています")
        q.pause=q.frames-q.active
        q.body_frames=q.active if q.still else q.frames
        q.stop=q.active
        onset+=q.moving+delay


def sample(v,t):
    a=clamp(t,0.,1.)*(len(v)-1)
    i=min(int(a),len(v)-2)
    # Preserve the measured samples and match the slopes between them.
    u=a-i
    left=.5*(v[i+1]-v[i-1]) if i else v[1]-v[0]
    right=.5*(v[i+2]-v[i]) if i+2<len(v) else v[-1]-v[-2]
    return v[i]+(v[i+1]-v[i])*u*u*(3-2*u)+u*(1-u)*(left*(1-u)-right*u)


def ramp(t):
    u=clamp(t,0,1)
    return u*u*u*(10+u*(-15+6*u))


def window(u):
    return ramp(u/.22)*ramp((1-u)/.22)


class Offer:
    """Plan the cue, support leg and settling independently of the requested hold."""
    def __init__(self, offset, duration, cue, lead, side, look, returning):
        self.offset=offset
        self.duration=duration
        self.cue=cue
        self.turn=lead
        self.look=look
        self.s=side
        self.returning=returning
        self.planted=False
        self.curves=tracks()
        self.neutral=self.curves["neutral"]
        self.arrived=None
        self.anchor=None
        self.swivel=0.

    def anticipate(self,r,req,synthesize,seconds):
        """Measure the swivel needed at this rig's destination on a disposable pose.
        This is an event-local prepass. It never keys a frame or advances the live clock.
        """
        from copy import copy
        probe=copy(self)
        probe.begin(req,1.,seconds)
        synthesize(r,dict(req,_phrase=probe,_measure_swivel=True),1.)
        self.swivel=probe.swivel

    def begin(self, req, t, seconds):
        self.clock=seconds+self.offset
        self.state=req["motion"]=="palm_up"
        self.attention=ramp((self.clock-self.cue+1.04)/.98) if self.cue is not None else 0.
        self.follow=0.
        if self.state:
            w=performance.amount(req)
            u=clamp(t/(1-req["hold"]),0,1)
            self.u=u+(.077 if w>0 else .045)*w*math.sin(math.pi*u)**2
            if self.arrived is None and u>=1:
                self.arrived=self.clock
            after=max(0.,self.clock-self.arrived) if self.arrived is not None else 0.
            self.follow=ramp((self.u-.705)/.33+after/.58)*ramp(1-after/.62)

    def ease_offered_hand(self,p):
        """Keep the free hand close to the forearm on the way to the hold.

        The angle is between elbow-wrist and wrist-middle MCP. These are
        staging parameters for the supplied figures, not joint limits.
        The shortest swing keeps the hand's roll and local finger poses.
        """
        rig=p.rig
        if not (self.state and self.planted and rig.obj.get("white_figure")
                and rig.obj.get("hm_bundled_actor")):
            return
        suffix=".L" if self.s>0 else ".R"
        role="hand"+suffix
        if not all(k+suffix in rig.names for k in ("hand","middle1","forearm")):
            return
        wrist=p.point(role)
        ray=p.point("middle1"+suffix)-wrist
        shaft=wrist-p.point("forearm"+suffix)
        alpha=ray.angle(shaft,0.)
        onset,softness=math.radians(11.8),math.radians(2.4)
        if onset<alpha<math.radians(80.):
            limit=onset+softness*math.tanh((alpha-onset)/softness)
            # Fade to the authored endpoint even for a non-neutral palm goal.
            weight=ramp((1.-self.u)/.08)
            swing=Quaternion(ray.cross(shaft),weight*(alpha-limit))
            p.set_delta(role,swing@p.delta(role))

    def keep_hand(self,p):
        """Keep the wrist centre and palm frame while the elbow and ribs settle.
        Continue the current bend plane. Never extend either bone to reach an anchor.
        """
        if self.arrived is None:
            self.ease_offered_hand(p)
            return 0.
        suffix=".L" if self.s>0 else ".R"
        a,b,c=(name+suffix for name in ("upper_arm","forearm","hand"))
        shoulder,elbow,wrist=(p.point(role).copy() for role in (a,b,c))
        if self.anchor is None:
            self.anchor=(wrist,p.delta(c).copy())
            return 0.
        goal,orientation=self.anchor
        ab,bc=elbow-shoulder,wrist-elbow
        axis=goal-shoulder
        d=axis.length
        if d>1.e-7:
            axis.normalize()
            bend=ab-axis*ab.dot(axis)
            if bend.length>1.e-7:
                x=clamp((ab.length_squared-bc.length_squared+d*d)/(2*d),-ab.length,ab.length)
                step=axis*x+bend.normalized()*math.sqrt(max(0.,ab.length_squared-x*x))
                upper=p.delta(a)
                lower=p.delta(b)
                p.set_delta(a,ab.rotation_difference(step)@upper)
                p.set_delta(b,bc.rotation_difference(goal-shoulder-step)@lower)
        p.set_delta(c,orientation)
        return (goal-p.point(c)).length

    def progress(self,name,role,t):
        u=clamp(t,0,1)
        if name=="back":
            # The recording begins at release. Allow a lead-in before dropping the arm.
            v=(u-.08)/1.13
            # Small follow-through. A literal handshake retraction strikes the thigh.
            g=.093 if role in ("elbow","hand","other") else .18
            delay={"hips":-.025,"head":.06,"shoulder":0.,"elbow":.028,"hand":.07,"other":.055}[role]
            standard=ramp((u-delay)/(.998-max(0.,delay)))
        else:
            v=u*1.08-.015
            g=.42 if role in ("elbow","hand") else .36
            standard=ramp((u-.015)/.955)
        signed=sample(self.curves[name][role],v)
        return standard+(signed-standard)*g*window(u)

    def torso(self,r,req,t,w,delivery):
        u=self.u if self.state else 0
        shoulders=self.progress("out","shoulder",u)
        support=self.progress("out","hips",u)
        p,feet=standing.upright(r,req,self.clock/4.6,clamp(shoulders*.47+w*.53,0.,1.),delivery)
        # Weight leaves the non-support leg independently of the ribcage and hand.
        # Anchor the actual ankles through the existing two-link solver after this change.
        h=r.height
        cycle=.5-.5*math.cos(2*math.pi*self.clock/self.duration)
        neutral=self.neutral
        sway=sample(neutral,cycle)-neutral[0]
        delta=r.vec(.33*sway[0],.36*sway[1],0)*h
        ready=self.attention*(1-ramp(u/.60))
        if self.cue is not None:
            load=ramp((self.clock-self.cue+1.44)/.92)*ramp((self.cue-self.clock)/.61)
            delta+=r.vec(-self.turn*.004,.002,0)*h*load
        if ready and "head" in r.names:
            p.set_delta("head",rotate(r.up,self.look*7.*ready)@p.delta("head"))
        if ready and "chest" in r.names:
            p.set_delta("chest",rotate(r.left,1.4*ready)@p.delta("chest"))
        if self.state:
            diff=support-shoulders
            delta+=r.vec(self.s*.009*diff,.009*diff,0)*h
            delta+=r.vec(self.s*.0016,.0024,0)*h*self.follow
        # Support the initial stance on the opposite hip, with the reaching
        # side one short step ahead. The shoe anchors stay fixed for the phrase.
        lead=self.turn
        for s in SIDES:
            d=1 if s=="L" else -1
            feet[s]+=r.front*(.034*h*lead*d)
        support_shift=clamp(support,0.,1.)
        # Keep the presenting wrist free without sliding the shoulder across the chest.
        travel=.45 if getattr(self,"planted",False) and r.obj.get("hm_actor")=="male" else 1.
        delta+=r.left*(-lead*(.012-.021*support_shift)*h*travel)
        saved=p.delta("spine")
        p.set_delta("hips",rotate(r.front,-lead*(2.3-3.7*support_shift))@p.delta("hips"))
        p.set_delta("spine",rotate(r.front,lead*(1.25-1.85*support_shift))@saved)
        margin=[]
        for s in SIDES:
            a,b,c=["%s.%s"%(k,s) for k in ("thigh","shin","foot")]
            x=(r.point(a)-r.point(b)).length
            y=(r.point(b)-r.point(c)).length
            # Place the pelvis as high as the more extended leg allows.
            rel=p.point(a)+delta-feet[s]
            height=rel.dot(r.up)
            knee=math.radians(6.5+3.2*math.sin(math.pi*support_shift)**2+1.8*self.follow)
            limit=x*x+y*y+2*x*y*math.cos(knee)-(rel-r.up*height).length_squared
            margin.append(math.sqrt(max(0.,limit))-height)
        # A hard minimum changes the vertical velocity at the support transfer.
        # Round it down, preserving the reach of both legs at the crossover.
        left,right=margin
        height=.5*(left+right-math.hypot(left-right,.005*h))
        p.offset_hips(p.point("hips")-r.point("hips")+delta+height*r.up)
        # A head turn is a separate cue. Maintain attention on the recipient during the wait.
        if self.state:
            if "head" in r.names:
                gaze=self.progress("out","head",min(1.,u*1.8))
                p.set_delta("head",rotate(r.left,1.7*self.follow)@rotate(r.up,self.s*9*(gaze-ramp(u/.58)))@p.delta("head"))
            if "chest" in r.names:
                p.set_delta("chest",rotate(r.left,(6.8 if self.planted else 3.4)*shoulders+1.25*math.sin(math.pi*shoulders)**2)@
                            rotate(r.front,self.s*1.5*shoulders)@p.delta("chest"))
        return p,feet

    def arm(self,r,req,side,w,t,delivery):
        # Start and end with the same targets as the production take, preserve clearance.
        if not self.state:
            return standing.arm_targets(r,req,side,w,self.clock/4.6,delivery)
        u=self.u
        if side!=req["side"]:
            other=self.progress("out","other",u)
            a,b=standing.arm_targets(r,req,side,other,self.clock/4.6,delivery)
            # Free arm trails the ribs; the two hands do not translate as one.
            swing=rotate(r.left,6.8*other+1.1*self.follow)
            spread=rotate(r.front,-self.s*(1.8 if r.obj.get("hm_actor")=="male" else 2.5)*other)
            elbow=spread@swing@b
            return elbow+spread@rotate(r.left,3.*other)@(a-b),elbow
        k=self.progress("out","elbow",u)
        j=self.progress("out","hand",u)
        _,b=standing.arm_targets(r,req,side,clamp(.86*k+.14*w,0,1),self.clock/4.6,delivery)
        c,d=standing.arm_targets(r,req,side,clamp(.85*j+.15*w,0,1),self.clock/4.6,delivery)
        # Move in an arc about each joint. Adding the diagonal offset and style
        # directly to the wrist used to pull it beyond the extended elbow.
        fore=c-d
        prep=math.sin(math.pi*clamp(u/.68,0.,1.))**2
        b=rotate(r.left,5.0*prep-1.1*self.follow)@b
        fore=rotate(r.left,-4.5*prep-(2.3-.7*delivery)*self.follow)@fore
        # Put lateral intent into the bent triangle before, not after, the IK solve.
        offset=r.left*(self.s*.115*clamp(w,0,1)) if req.get("recipient")=="diagonal" else r.vec(0,0,0)
        arc=performance.arm_arc(r,side,w,delivery,"palm_up")*.55
        if self.planted and req.get("recipient")=="diagonal":
            # Keep a visible elbow gap. Let the forearm descend toward the
            # recipient and turn the wrist in front of the elbow, not at its side.
            reach=ramp((u-.22)/.72)
            b=rotate(r.left,-2.2*reach)@b
            fore=rotate(r.left,10.5*reach)@fore
            # Clear the near thigh first. Reorient after the fingertips pass the leg.
            guide=ramp((u-.29)/.51)
            elbow=unit(b+offset*(.42-.18*guide)+arc*.32)*b.length
            forearm=unit(fore+offset*(.58-.535*guide)+arc*.68)*fore.length
        else:
            elbow=unit(b+offset*.42+arc*.32)*b.length
            forearm=unit(fore+offset*.58+arc*.68)*fore.length
        return elbow+forearm-offset-arc,elbow

    def recovery(self,previous,p,u,blend_pose):
        r=p.rig
        saved={k:q.copy() for k,q in p.q.items()}
        blend_pose(previous,p,clamp(self.progress("back","hips",u),0.,1.))
        side="L" if self.s==1 else "R"
        for role,bone in r.names.items():
            part=role.split(".")[0]
            if part in ("foot","thigh","shin","toe","hips"):continue
            channel="head" if part in ("head","neck") else "shoulder"
            if role.endswith((".R",".L")):
                if role[-1]!=side:channel="other"
                elif part=="upper_arm":channel="elbow"
                elif part!="clavicle":channel="hand"
            k=self.progress("back",channel,u)
            if channel=="hand" and part not in ("hand","forearm"):
                k=ramp((u-.14)/.83)
            if channel=="hand" and part=="hand":k=.70*k+.30*ramp((u-.10)/.79)
            p.q[bone]=previous.q.get(bone,IDENTITY).slerp(saved.get(bone,IDENTITY),clamp(k,0.,1.))
        p.cache.clear()
        # Secondary swing follows release, not a sine added to a stationary hold.
        for role,ch,amp in (("upper_arm.","elbow",1.3),("forearm.","hand",1.6)):
            delay=.08 if ch=="hand" else 0.
            settle=ramp((u-.40-delay)/.34)*ramp((1.-u)/(.36-delay*.4))
            if settle>0:p.set_delta(role+side,rotate(r.left,amp*settle)@p.delta(role+side))
        # Give the descending fingers a curved path around the near thigh.
        # Redirect the forearm before the knuckles reach hip height, then let go.
        outward=ramp((u-.32)/.34)*ramp((1.-u)/.34)
        fore="forearm."+side
        p.set_delta(fore,rotate(r.front,self.s*3.*outward)@p.delta(fore))


def plan(r,sequence,timings):
    """Use one support configuration per uninterrupted set of planted offers."""
    result=[None]*len(sequence)
    if not {"hips","spine"} <= r.names.keys():
        return result
    def eligible(item):
        return (standing.available(r,item) and item.get("contact","auto") in ("both","auto")
                and not any(item.get(k) is not None for k in
                            ("object","target_world","direction_world","palm_world","overlay")))
    i=0
    while i<len(sequence):
        if not eligible(sequence[i]):
            i+=1
            continue
        start=i
        while i<len(sequence) and eligible(sequence[i]):
            i+=1
        events=sequence[start:i]
        if not r.obj.get("white_figure") and not any(
                e["motion"]=="palm_up" and e.get("pause_at")=="hold" for e in events):
            continue
        sign=lambda item: 1 if item["side"]=="L" else -1
        lead=next((sign(item) for item in events if item["motion"]=="palm_up"),-1)
        fps=timings[start].fps
        offset=0
        duration=(sum(q.span for q in timings[start:i]) if timings[start].onset is not None else
                  (sum(q.body_frames for q in timings[start:i])-1)/fps)
        for k,item in enumerate(events,start):
            offer=item["motion"]=="palm_up"
            returning=not offer and k>start and sequence[k-1]["motion"]=="palm_up"
            side=sign(sequence[k-1]) if returning else sign(item)
            next_offer=k+1<i and sequence[k+1]["motion"]=="palm_up"
            cue=offset if offer and k>start and sequence[k-1]["motion"]=="stand" else None
            if not offer and next_offer:
                cue=offset+timings[k].span
            look=sign(sequence[k+1]) if not offer and next_offer else side
            result[k]=Offer(offset,duration,cue,lead,side,look,returning)
            result[k].planted=any(e["motion"]=="palm_up" and e.get("pause_at")=="hold" for e in events) and not any(e.get("steps") for e in sequence)
            offset+=timings[k].span
    return result
