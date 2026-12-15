"""Weight transfer onto a fixed chair for a fresh, bundled sit/stand take."""
import math
from rig import SIDES, rotate
from study import Body, sign

def phase(t,start,end):
    x=max(0.,min(1.,(t-start)/(end-start)))
    return x*x*x*(10+x*(6*x-15))

def stepping(u):
    return .068<u<.392

# Terminal angles in degrees, fitted to the two posed mannequin meshes.
# These are rig-specific animation settings, not joint limits.
# Upper pitch, forearm pitch, upper spread, forearm yaw, palm pitch, roll, yaw.
LAP={
    "male": {'L': (8.44, 59.065, 3.331, 20.501, 68.96, 76.665, 10.543), 'R': (8.62, 58.306, 2.0, 19.351, 68.783, 76.261, 9.981)},
    "female": {'L': (2.399, 60.315, 2.251, 23.017, 72.355, 101.631, 13.792), 'R': (4.947, 58.222, 2.261, 23.083, 70.221, 101.288, 15.414)},
}

class Transfer:
    def __init__(self,r):
        self.body=b=Body(r)
        self.r=r
        # Distances are in body heights. Leave clearance for the clothed male
        # trousers and fit against the actual surfaces again after keying.
        self.z=b.ankle+b.leg*.51
        self.end=-b.leg*.39
        self.seat=b.point(0,self.end-.038,self.z-(.071 if not b.bundled and not b.small else .058))
        # Pre-fit the pelvis arc to the seated surface height. Otherwise
        # projecting the pelvis out of the chair clips the bottom of the arc.
        # Measured at rest on the two white and two clothed meshes, in heights.
        if b.bundled:
            self.z+=.00861 if b.small else .00492
        else:
            self.z+=.01310 if b.small else .05346
        self.cloth_lift=.0058 if not b.bundled and not b.small else 0.
        self.feet={}
        for s in SIDES:
            k=sign(s)
            foot=rotate(r.up,k*4)
            self.feet[s]=(b.point(.079*k,k*.008+.005,b.sole(s,foot)),foot)

    def pose(self,t,item,elapsed=0.,duration=0.):
        b,r=self.body,self.r
        sit=item["motion"]=="sit"
        u=t if sit else 1.-t
        # Transfer onto the left leg before repositioning the right foot.
        step=phase(u,.068,.392)
        lift=4*step*(1-step)
        shift=phase(u,0.,.165)*(1-phase(u,.235,.46))
        sink=phase(u,.172,.82)
        load=phase(u,0.,.51)*(1.-phase(u,.55,.99))
        gaze=phase(u,.005,.43 if sit else .56)*(1.-phase(u,.53,.98))
        if sit:
            # Keep the trunk over the planted leg as the free foot moves back.
            drive=phase(u,.19,.50)*(1.-phase(u,.52,.83))
        else:
            # Lead with the trunk before the pelvis rises, then unfold.
            drive=phase(t,0.,.32)*(1.-phase(t,.33,.64))
        twist=1.5*load-4*(1-step)
        # A seated live pause keeps the support pose. Taper the chest and
        # head motion at both joins, including a pause shorter than one breath.
        breath=0.
        if elapsed>0. and duration>0.:
            edge=min(.75,duration*.5)
            envelope=phase(elapsed,0.,edge)*phase(duration-elapsed,0.,edge)
            breath=envelope*min(1.,duration/1.8)*math.cos((elapsed-.5*duration)*math.tau/3.6)
        # Some rigs parent both thighs through the first spine bone.
        # Start the breath above it to keep the pelvis and legs planted.
        p=b.torso(1.+13*load,3.+23*load+6*drive,
                  4+32*load+10*drive-.8*breath,3+24*gaze+3*drive-.45*breath,twist,0,0)
        forward=self.end*phase(u,.165,.815)+.009*load+(.006 if sit else .017)*drive+.052*(1-step)
        b.center(p,.003*load+.026*shift,forward,
                 (b.ankle+b.leg-.009)*(1-sink)+(self.z+self.cloth_lift*load)*sink)
        for s in SIDES:
            k=sign(s)
            target,foot=self.feet[s]
            if s=="R":
                target=target+b.h*r.vec(-.022*lift,.124*(1-step),.014*lift)
            b.leg_to(p,s,target,r.front+r.left*(.11*k),foot)
            lag=k*.047 if sit else -.037*k
            if sit and b.bundled and not b.small:
                lag=0.03*k
            arm=phase(u,.05+lag,.52+lag)*(1-phase(u,.57+lag,.97+lag))
            start,end=(.42,.91) if b.small else (.46,.935)
            rest=phase(u,(start if sit else .50)+lag,(end if sit else .955)+lag)
            # Terminal forearm pitches (left, right), fitted against the posed
            # thigh and clothing surfaces. Keep the palm tangent independent.
            if b.bundled:
                left,right=(-1.85,-4.75) if b.small else (-9.05,-9.75)
            else:
                left,right=(5.9,1.9) if b.small else (7.0,-.55)
            offset=left if s=="L" else right
            upper=-6+(9+4*k)*sink+(2-5*k)*arm-5*k*(1-step)
            elbow=14+(28+14*k)*sink+(5-3*k)*arm-4*k*(1-step)
            upper+=(4-4*k)*rest
            # Keep the longer arms near the knee on descent. Their forward
            # reach on ascent helps carry the torso past the seated position.
            swing=.22 if sit and not b.small else .8
            upper+=swing*(6-4*k)*drive
            elbow+=swing*(8-6*k)*drive
            elbow+=(65+offset-42-14*k)*rest
            # Clear the knee before the weight is settled on the seat.
            elbow+=(11 if b.bundled and not b.small else 4)*4*rest*(1-rest)
            spread=16-10*rest+(4-2*k)*arm
            if sit and b.bundled and not b.small:
                # The two hands settle separately. Leave the final contact
                # pose intact, so the pause and rise keep the same anchors.
                drift=0.71*phase(u,.13,.43)*(1.-phase(u,.57,.91))
                upper+=(-4.2+2*k)*drift
                elbow+=(-6.5+4*k)*drift
                spread+=(2.7-k)*drift
            pitch=elbow-7+(22-offset)*rest-3*arm
            roll=16+46*rest
            fore_yaw=23*rest
            palm_yaw=0.
            if b.bundled and rest:
                fit=rest
                a,e,w,fy,h,rot,hy=LAP["female" if b.small else "male"][s]
                upper+=(a-7)*fit
                elbow+=(e-65-offset)*fit
                spread+=(w-6)*fit
                fore_yaw+=(fy-23)*fit
                pitch+=(h-80)*fit
                roll+=(rot-62)*fit
                palm_yaw=-k*hy*fit
            if sit and b.bundled and not b.small:
                # Bend the elbow as the shoulder descends. Narrow the arms
                # before rolling the palm, then settle over the knee. These
                # cues fade completely before the shared seated hold.
                reach=phase(u,.15+lag,.505+lag)*(1-phase(u,.545+lag,.86+lag))
                follow=phase(u,.25+lag,.735+lag)*(1-phase(u,.725+lag,.945+lag))
                bend=phase(u,.135+lag,.565+lag)*(1-phase(u,.58+lag,.935+lag))
                arrive=phase(u,.515+lag,.72+lag)*(1-phase(u,.72+lag,.89+lag))
                spread-=(8.-2*k)*reach+(3.5-k)*follow
                upper-=(16.-1.5*k)*bend
                elbow+=(10.-3.5*k)*bend-2.*follow-(4.+k)*arrive
                pitch+=(10.-3.*k)*bend-2.*follow-3.5*arrive
                roll+=13.*bend
                fore_yaw+=(3.-1.4*k)*follow
                # Let the forearm clear the kneecap before rolling the palm down.
                # Keep the arm close enough to drape over the leg at contact.
                carry=phase(u,.17+lag,.55+lag)*(1.-phase(u,.60+lag,.92+lag))
                settle=phase(u,.26+lag,.61+lag)*(1.-phase(u,.64+lag,.92+lag))
                if s=="L":
                    carry=.37*phase(u,.21,.543)*(1.-phase(u,.547,.77))
                    settle=.36*phase(u,.235,.571)*(1.-phase(u,.574,.79))
                spread-=1.1*k*shift
                upper+=1.2*carry
                elbow+=8.2*carry
                pitch+=6.8*settle
                fore_yaw+=2.0*phase(u,.27+lag,.62+lag)*(1.-phase(u,.65+lag,.88+lag))
                if s=="L":
                    # Draw this elbow back with the torso. Release the pitch
                    # earlier than the upper arm so the palm trails the knee.
                    fold=phase(u,.245,.592)*(1.-phase(u,.612,.85))
                    guide=phase(u,.31,.565)*(1.-phase(u,.57,.763))
                    upper-=17.0*fold
                    spread-=3.5*phase(u,.25,.55)*(1.-phase(u,.62,.84))
                    elbow+=1.2*guide
                    pitch+=0.25*guide
                    fore_yaw-=1.85*guide
                else:
                    draw=phase(u,.242,.535)*(1.-phase(u,.55,.811))
                    guide=phase(u,.28,.545)*(1.-phase(u,.557,.735))
                    upper-=5.8*draw
                    elbow+=1.4*guide
                    pitch+=4.6*guide
                    fore_yaw-=2.8*phase(u,.18,.44)*(1.-phase(u,.545,.806))
            b.fk(p,s,(upper,elbow),spread=spread)
            fore="forearm."+s
            p.set_delta(fore,rotate(r.up,-k*fore_yaw)@p.delta(fore))
            # On the smaller mesh the terminal palm roll is shared with
            # the shoulder to avoid excessive forearm twist.
            openness=.36+.23*arm+.4*rest
            curls=None
            if sit and b.bundled and not b.small:
                # The outside fingers fold first. Restore the fitted pose before loading the lap.
                curls={}
                for rank,(digit,amount) in enumerate((("pinky",1.),("ring",.73),("middle",.34),("index",.10))):
                    delay=.014*rank
                    relax=phase(u,.11+delay,.45+delay)*(1.-phase(u,.56+lag+delay,.82+lag+delay))
                    if s=="R":
                        relax+=.4*phase(u,.56+delay,.725+delay)*(1.-phase(u,.736+delay,.84+delay))
                    curls[digit]=.18+(.025-.18)*openness+(.11 if s=="L" else .166)*amount*relax
            b.palm(p,s,pitch,roll,openness,t,fast=True,yaw=palm_yaw,curls=curls,
                   shoulder_roll=13*k*rest if b.bundled and b.small else 0.)
        self.contacts=["L"] if stepping(u) else list(SIDES)
        return p
