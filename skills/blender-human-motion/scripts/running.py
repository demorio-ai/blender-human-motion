"""Fit a level jogging stride to the bound legs. Coordinate the rolling sole, torso and arm swing."""
import math
from rig import SIDES,rotate,clamp
from contact import resting_lift
from controls import foot_lock


# Artist's normalized ankle path for one stride (phase, fore, height, pitch,
# derivative of fore, derivative of height, derivative of pitch). The planted
# interval has exactly the opposite velocity to the pelvis. Heights are measured
# above the rest ankle. The following leg swings through after toe off.
KNOTS=(
    (0., .165, .0, 0., -1.50, 0., 0.),
    (.115,-.0075, .0, 0., -1.50, 0., 0.),
    (.19,-.120, .017, 8., -1.50, .38, 190.),
    (.31,-.263, .103,43., -.49,1.07,310.),
    (.43,-.261, .216,70., .45,.48,68.),
    (.57,-.142, .223,65., 1.26,-.40,-154.),
    (.76, .122, .087,23., 1.25,-.75,-245.),
    (.90, .190, .039,0., 0.,-.40,-42.),
    (1., .165, .0, 0., -1.50,0.,0.))


# The studio figures need a little more time to sweep the foot back before
# landing. During support x'(u) stays at -1.50 to cancel root travel.
STUDIO=(
    (0., .137, .0, 0., -1.50, 0., 0.),
    (.115,-.0355, .0, 0., -1.50, 0., 0.),
    (.19,-.148, .017, 8., -1.50, .38, 190.),
    *KNOTS[3:7],
    (.87, .186, .039, 0., 0., -.50, -42.),
    (1., .137, .0, 0., -1.50, 0., 0.))


# The final approach brakes before the first floor contact. Between
# phase .97 and the next stance, root travel cancels the ankle velocity.
ROLLING=(
    (0., .137, .0, 0., -1.50, 0., 0.),
    (.115,-.0355, .0, 0., -1.50, 0., 0.),
    (.19,-.148, .017, 8., -1.50, .38, 190.),
    (.31,-.263, 0.1,43., -.49,1.07,310.),
    *KNOTS[4:7],
    (.87, .172, .039,0., .34,-.50,-42.),
    (.97, .182, .0024,0., -1.50,-.16,0.),
    (1., .137, .0, 0., -1.50, 0., 0.))


def ankle(u,knots=KNOTS):
    for a,b in zip(knots,knots[1:]):
        if u<=b[0]:
            span=b[0]-a[0]
            v=clamp((u-a[0])/span,0,1)
            w=v*v*(3-2*v)
            return [a[i]*(1-w)+b[i]*w+span*v*(1-v)*((1-v)*a[i+3]-v*b[i+3]) for i in range(1,4)]


def stride(p,t,delivery,fitted=False,profiles=None):
    r=p.rig
    if profiles:
        stabilize(p,t)
    if not hasattr(r,"jog_geometry"):
        legs=[sum((r.point(a+"."+s)-r.point(b+"."+s)).length for a,b in (("thigh","shin"),("shin","foot"))) for s in SIDES]
        r.jog_geometry=min(legs)/.515,resting_lift(r)
    length,lift=r.jog_geometry
    if fitted:lift+=.00028*r.height
    broad=fitted and r.obj.get("hm_actor")=="female"
    phase=(t-.02)%1
    # Continuous compression on stance and extension into flight.
    drop=.043+.008*math.cos(2*math.tau*(phase-.055))+.003*delivery
    sway=.014*math.cos(math.tau*(phase-.10))
    start=r.point("hips")
    pace=.78
    advance=1.50*pace*t*length
    p.offset_hips(r.vec(sway*length,advance,lift-drop*length))
    support=[]
    for s in SIDES:
        u=(phase-(0 if s=="L" else .5))%1
        fore,height,pitch=ankle(u,ROLLING if profiles else STUDIO if fitted else KNOTS)
        if u<=.19:support.append(s)
        fore*=pace
        base=r.point("foot."+s)
        swing=clamp((u-.19)/.81,0,1)
        arc=math.sin(math.pi*swing)**2
        # Match the mesh clearance of this specific pair of thighs. These
        # offsets are not a gait rule for any other character.
        width=0.034+0.011*arc if broad else .032+.015*arc
        lateral=(1 if s=="L" else -1)*width
        goal=base+r.vec(lateral*length-(base-start).dot(r.left),
                        advance+fore*length-(base-start).dot(r.front),lift+height*length)
        if broad and profiles:
            toe_off=math.sin(math.pi*clamp((u-.104)/.137,0,1))**2
            pitch+=3.2*toe_off
        elif broad:
            pitch+=1.2*math.sin(math.pi*clamp((u-.115)/.130,0,1))**2
        heading=rotate(r.left,pitch)
        if profiles:
            from stride import ease
            profile=profiles[s]
            roll,rise=profile.at(math.radians(pitch))
            dz=rise-profile.h[200]
            base_x=(.137-1.5*u)*pace*length
            release=ease(u,.19,.31)
            if u<.31:
                clearance=height*length-dz
                # At release keep the rolling foot seated on the actual surface.
                goal+=r.front*((base_x+roll-fore*length)*(1-release))
                lift_off=.009*length*math.sin(math.pi*clamp((u-.19)/.12,0,1))**2
                goal+=r.up*(max(0.,clearance)*release-clearance+lift_off)
            extra=0.056*math.sin(math.pi*clamp((u-.212)/.262,0,1))**2
            goal-=r.front*(extra*length)
        elif "toe."+s in r.names:
            # During push-off pivot around the ball, then release it smoothly.
            d=r.point("toe."+s)-base
            u0=clamp((u-.19)/.12,0,1)
            hold=(1-u0*u0*(3-2*u0))
            goal+=r.front*((d-heading@d).dot(r.front)*hold)
        # Keep the medial thigh clearance on approach, bring the knee back
        # into the forward plane as the leg folds during recovery.
        peak=math.sin(math.pi*clamp((u-.235)/.59,0,1))**2
        pole=0.062-0.02*peak
        foot_lock(p,s,goal,heading,knee_out=pole if broad else .05)
    if fitted:carriage(p,.66,profiles,t)
    return support


def carriage(p,gain,profiles,t):
    r=p.rig
    # Dampen frontal lean before adjusting the shoulder line and head.
    up=p.delta("chest")@r.up
    across=up.dot(r.left)
    aim=(up-r.left*(gain*across)).normalized()
    turn=up.rotation_difference(aim)
    p.set_delta("chest",turn@p.delta("chest"))
    if profiles:
        shoulders=p.point("upper_arm.L")-p.point("upper_arm.R")
        flat=shoulders-r.up*(0.685*shoulders.dot(r.up))
        p.set_delta("chest",shoulders.rotation_difference(flat)@p.delta("chest"))
        yaw=math.atan2((p.delta("chest")@r.front).dot(r.left),(p.delta("chest")@r.front).dot(r.front))
        turn=rotate(r.up,-.18*math.degrees(yaw))
        p.set_delta("chest",rotate(r.left,5)@turn@p.delta("chest"))
        p.set_delta("head",rotate(r.left,4)@p.delta("head"))
    # Aim the elbows under their shoulders, then guide the hands ahead.
    for side in SIDES:
        sign=1 if side=="L" else -1
        for part,k,target in [("upper_arm","forearm",.136),("forearm","hand",.094)]:
            role=part+"."+side
            point=p.point(k+"."+side)
            base=p.point(role)
            d=point-base
            x=(point-p.point("hips")).dot(r.left)
            new=d+r.left*(sign*target*r.height-x)*gain
            if profiles and part=="upper_arm":
                new+=r.front*(.090*max(0.,d.dot(r.front))+.033*d.length)
                new-=r.up*(.13*max(0.,-d.dot(r.front)))
            p.set_delta(role,d.rotation_difference(new)@p.delta(role))
        if profiles:
            from controls import fingers
            fingers(p,side,"",1.,0.,curls={k:b+.015*math.sin(math.tau*t+sign*math.pi*.5-i*.28)
                 for i,(k,b) in enumerate([("thumb",.18),("index",.235),("middle",.26),("ring",.28),("pinky",.30)])})


def stabilize(p,t):
    """Periodic cubic B-spline on the original hip and lumbar channels.
    Keep nearby quaternions in the same hemisphere before averaging.
    A discontinuous parent velocity also affects a locked ankle.
    """
    from clips import retarget
    from mathutils import Quaternion
    r=p.rig
    slots=24
    if not hasattr(r,'pace_cache'):
        r.pace_cache=[retarget(r,'Jog_Fwd_Loop',k/slots).q for k in range(slots)]
    x=t*slots
    i=math.floor(x)
    u=x-i
    weights=((1-u)**3,4-6*u*u+3*u**3,1+3*u+3*u*u-3*u**3,u**3)
    for role in ['hips','spine']:
        n=r.names[role]
        samples=[r.pace_cache[(i+j)%slots][n].copy()for j in (-1,0,1,2)]
        for rot in samples:rot.make_compatible(samples[1])
        p.q[n]=Quaternion(tuple(sum(w*v[k]for w,v in zip(weights,samples))for k in range(4))).normalized()
    p.cache.clear()
