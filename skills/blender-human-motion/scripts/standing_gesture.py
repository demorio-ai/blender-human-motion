"""Standing actions on a measured biped. Timings are animation choices, not ROM limits."""
from math import sin,cos,pi
from rig import SIDES,DIGITS,rotate
from intent import LIBRARY

ACTIONS=frozenset(("tilt","shrug","breathe","adjust","weight","gaze","laugh","confused",
                   "surprise","angry","spread","explain","open","point","fidget","squat"))
FINGERS={"open","point","fidget"}
COLLARS={"shrug","surprise","confused"}

def validate(r,item):
    name=item["motion"]
    if name not in ACTIONS:return
    side=item.get("side","R")
    if name=="gaze":
        import bpy,facial
        channels=facial.controls(r,name,side)
        if len(channels)!=2 or not all(c.get("bone") for c in channels):
            raise ValueError("視線移動には頭の下に左右一組の眼球ボーンが必要です。頭の向きだけでは判定しません")
        left,right=(r.obj.pose.bones[c["bone"]] for c in channels)
        if (left.bone.head_local-right.bone.head_local).dot(r.left)<=1e-5:
            raise ValueError("眼球の位置と左右の名前が一致しません")
        ad=r.obj.animation_data
        for eye in (left,right):
            if (any(eye.lock_rotation) or eye.lock_rotations_4d and eye.lock_rotation_w
                    or eye.matrix_basis.to_quaternion().to_exponential_map().length>1e-5
                    or (ad and any(d.data_path.startswith(eye.path_from_id()+".") for d in ad.drivers))):
                raise ValueError("眼球に既存の回転・ロック・制御があるので保持します "+eye.name)
            linked=False
            for obj in bpy.context.scene.objects:
                if obj.type!="MESH" or obj.find_armature()!=r.obj:continue
                group=obj.vertex_groups.get(eye.name)
                if (group and eye.bone.use_deform and any(g.group==group.index and g.weight>.01
                        for v in obj.data.vertices for g in v.groups)):
                    linked=True
                    break
            if not linked:raise ValueError("眼球とメッシュの対応を確認できません "+eye.name)
    if name in FINGERS:
        if r.palm_reference(side)!="pinky1":
            raise ValueError("指の動作には手のひらの基準と5本の指が必要です")
        r.require([d+str(i)+"."+side for d in DIGITS for i in range(1,4)])
    if name in COLLARS:r.require(["clavicle."+s for s in SIDES])
    if name in ("breathe","adjust","laugh","angry","squat"):
        r.require(["chest"])

def smooth(t):
    x=max(0.,min(1.,t))
    return x*x*x*(10-15*x+6*x*x)

def pulse(t,delay=0.):
    return smooth((t-.06-delay)/.34)-smooth((t-.61-delay)/.34)

class Gesture:
    def __init__(self,name,t,side):
        self.name,self.t,self.side=name,t,side
        self.sign=1 if side=="L" else -1
        self.a=pulse(t)
        self.head=pulse(t,-.04)
        self.chest=pulse(t,-.018)
        self.data=LIBRARY[name].get("body",{})
        self.bounce=self.a*sin(6*pi*(t-.15)) if name=="laugh" else 0.
        self.squat=self.a if name=="squat" else 0.

    def translation(self,solver):
        length=solver.length
        shift=self.data.get("shift",0.)*self.sign*self.a
        if self.name=="explain":shift=.012*self.sign*self.chest
        if self.name=="weight":
            span=abs((solver.home["L"]-solver.home["R"]).dot(solver.r.left))
            shift*=min(1.,span/(.18*length))
        return (length*shift*solver.sway_factor,-length*.138*self.squat,
                length*(-.175*self.squat+.006*self.bounce))

    def torso(self,p):
        r=p.rig
        name=self.name
        lean=self.chest*self.data.get("lean",0.)
        tilt=self.data.get("tilt",0.)*self.head
        yaw=self.data.get("head_yaw",0.)*self.head
        nod=self.data.get("nod",0.)*self.bounce
        if name=="gaze":yaw=self.data["head_yaw"]*smooth((self.t-.12)/.50)
        if name=="breathe":lean=-2.5*sin(pi*self.t)**2
        if name=="explain":yaw=7.*self.head
        if name=="weight":tilt=3.*self.head
        if name=="laugh":lean+=2.*self.bounce
        # Apply absolute deltas, not a repeated bend for every spine link.
        base={k:p.delta(k) for k in ("spine","chest","neck","head") if k in r.names}
        for k,u,v,w in (("spine",.46,.08,.08),("chest",1.,.18,.17),
                        ("neck",.65,.68,.62),("head",.32,1.,1.)):
            if k not in r.names:continue
            pitch=lean*u+nod*v
            p.set_delta(k,rotate(r.up,yaw*w*self.sign) @ rotate(r.front,-tilt*v*self.sign)
                        @ rotate(r.left,pitch) @ base[k])

    def collar(self,p,s,sign):
        if self.name in COLLARS:
            amount=self.data["shrug"]*pulse(self.t,.028 if s!=self.side else -.02)
            if self.name=="confused" and s!=self.side:amount*=.42
            p.joint("clavicle."+s,p.rig.front,sign*amount)

    def arm(self,s):
        # Added swing (degrees), elbow flexion and lateral spread as a
        # fraction of the segment. The solver supplies the clearance at rest.
        lead=s==self.side
        a=pulse(self.t,.032 if not lead else -.012)
        f=pulse(self.t,.047 if not lead else .022)
        name=self.name
        if name=="squat":return 68*a,7*f,.07*a
        if name=="spread":return 37*a,14*f,.87*a
        if name=="explain":
            beat=sin(4*pi*self.t)*a*(1 if lead else -1)
            return (34 if lead else 22)*a+5*beat,(46 if lead else 37)*f+7*beat,.16*a
        if name=="surprise":return 32*a,45*f,.23*a
        if name=="confused":return 14*a,(44 if lead else 24)*f,.14*a
        if name=="shrug":return 9*a,13*f,.09*a
        if name=="angry":return -4*a,12*f,.065*a
        if name=="laugh":return 8*a,12*f+2*self.bounce,.02*a
        if name=="breathe":return -.95*a,.6*f,.016*a
        if name=="weight":return (-3 if lead else 4)*a,2*f,.03*a
        if name=="adjust":return (6 if lead else -4)*a,4*f,.03*a
        if lead:
            if name=="point":return 86*a,-6*f,-.055*a
            if name=="open":return 43*a,29*f,.03*a
            if name=="fidget":return 13*a,16*f,.025*a
        return 0.,0.,0.

    def fingers(self,p,s,index_gain=1.):
        from controls import fingers
        name=self.name
        if name in FINGERS and s!=self.side:return
        shape={"spread":"open","surprise":"surprise","explain":"palm_up","angry":"fist"}.get(name,name)
        if name in FINGERS or name in ("spread","surprise","explain","angry"):
            weight=pulse(self.t,.045)
            # Leave space within the half-closed hand. No contact is asserted.
            if name=="angry":weight*=.38
            fingers(p,s,shape,weight,self.t,index_gain=index_gain)
