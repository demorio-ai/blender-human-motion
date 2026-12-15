"""Three everyday hand actions. Plan each wrist from a rigid prop, then solve the arm."""
import math
import json
import bpy
from mathutils import Vector as V,Matrix
from rig import alignment,rotate,solve_limb,DIGITS,SIDES,unit
from controls import synthesize,orient_hand,share_palm_twist,finger_axis
from intent import normalize,HOME
import grasp_props as prop

X,Y,Z=map(V,((1,0,0),(0,1,0),(0,0,1)))
I=Matrix.Identity(3)
def basis(x,y):
    x=unit(V(x))
    z=unit(x.cross(V(y)))
    return Matrix([x,z.cross(x),z]).transposed()

def ramp(t,a,b):
    v=max(0.,min(1.,(t-a)/(b-a)))
    return v*v*v*(10.+v*(6.*v-15.))

def curl(p,side,spec,u):
    r=p.rig
    _,palmar,radial=r.palm_axes(side)
    for d,lag,start,end in zip(DIGITS,(.35,-.08,-.12,-.17,-.22),spec['open'],spec['fingers']):
        v=u-u*(1.-u)*lag
        angles=[a+(b-a)*v for a,b in zip(start,end)]
        for n in (1,2,3):
            name=d+str(n)+'.'+side
            q=rotate(finger_axis(r,d,n,side),angles[n-1])
            if n==1:
                axis=radial if d=='thumb' else -palmar
                q=rotate(axis,angles[3]*(1 if side=='R' else -1))@q
            p.set_delta(name,p.parent_delta(name)@q)

class Table:
    """Canonical right-hand scene. Reflect both the bone goals and object geometry for left use."""
    def __init__(self,r,seq,base):
        self.r=r
        self.main=seq['side']
        self.kind={'phone_grip':'phone','pen_grip':'pen','kitchen_prep':'handle'}[seq['motion']]
        self.data=json.loads((HOME/'motions/hand-shapes.json').read_text('utf8'))[r.obj['hm_actor']]
        self.k=self.data[self.kind]['scale']
        self.mirror=Matrix.Diagonal(V((-1.,1.,1.))) if self.main=='L' else I
        self.unworld=r.obj.matrix_world.inverted()
        self.to_local=self.unworld.to_3x3()@self.mirror
        self.parts={}
        self.fixed=[]
        def point(k):return self.mirror@(r.obj.matrix_world@base.point(k))*1000
        a,b=[point("upper_arm."+s)for s in SIDES]
        self.center=(a+b)*.5
        self.center.x=0
        self.kinds=[self.kind]+(['guide'] if self.kind=='handle' else [])
        for kind in self.kinds:
            self.parts[kind]=prop.components(kind,self.k,self.main=='L')
        self.layout()

    def layout(self):
        k=self.k
        if self.kind=='phone':
            self.rest=basis((.44,-.89,-.088),(.84,.51,-.08))
            self.wrist=self.center+V((-150,-297,-306))*k
        elif self.kind=='pen':
            self.rest=basis((.64,-.77,-.19),(.55,.5,-.70))
            self.wrist=self.center+V((-112,-301,-307))*k
        else:
            if self.r.obj['hm_actor']=='male':
                root,az,reach,roll=((-81,-252,-366),0,130,17)
            else:
                root,az,reach,roll=((-80,-306,-399),9,145,20)
            if self.main=='L':root=(root[0]-16,root[1],root[2])
            self.yaw=rotate(Z,az).to_matrix()
            self.rest=self.yaw@rotate(-Y,29 if self.main=='R' else 32).to_matrix()@Matrix([-Z,X,-Y]).transposed()@Matrix(self.data['handle']['axes'])
            self.wrist=self.center+V(root)*k
            self.anchor=self.wrist+self.rest@V(self.data['handle']['center'])
            self.food=self.anchor+self.yaw@V((158,-reach,-26))*k
            self.guide=self.yaw@rotate(X,roll).to_matrix()@basis((0,-1.,0.),(0.,0.,-1.))
        self.station()

    def station(self):
        kind,k=self.kind,self.k
        center=self.wrist+self.rest@V(self.data[kind]['center'])
        obj_axes=self.rest@Matrix(self.data[kind]['axes']).transposed()
        def add(name,dims,material,radius,pos,axes=I):
            obj=prop.box(name,V(dims)*k,material,radius*k)
            self.locate(obj,pos,axes)
            self.fixed.append(obj)
        if kind=='handle':
            add('cutting board',(398,218,17),prop.WOOD,5,self.anchor+self.yaw@V((101,-185,-56.55))*k,self.yaw)
            add('counter',(780,440,24),(.32,.41,.43),5,self.anchor+self.yaw@V((89,-292,-77.1))*k,self.yaw)
            for i in (-1,1):
                add('blade rest '+str(i),(9,22,15.98),prop.INK,1.6,
                    self.anchor+self.yaw@V((i*6.2,-94,-40.05))*k,self.yaw)
        elif kind=='phone':
            foot=center+obj_axes@V((0,30*k,-76*k))
            add('dock',(36,13,45),prop.INK,3,foot-obj_axes@Z*22.56*k,obj_axes)
            add('base',(85,93,12),prop.NAVY,4,foot-V((0,0,50.9))*k)
        else:
            tip=center-obj_axes@Z*43.2*k-.65*k*Z
            profile=[(-23,21),(-21,23),(-16,23),(9,19),(10,17),(10,14),(0,4)]
            rest=prop.lathe('pen rest',[(z*k,rad*k) for z,rad in profile],prop.WOOD)
            self.locate(rest,tip+(obj_axes@Z-((obj_axes@Z).z)*Z)*4*k,I)
            self.fixed.append(rest)
        if kind!='handle':
            spot=foot if kind=='phone' else tip
            add('desk',(390,325,15),(.32,.41,.43),6,spot-V((0,0,64.45 if kind=='phone' else 30.51))*k)

    def locate(self,obj,c,axes,frame=None):
        prop.place(obj,self.mirror@c,self.mirror@axes@self.mirror,frame)

    def goal(self,kind,t):
        k=self.k
        spec=self.data[kind]
        lift=ramp(t,.43,.77)
        settle=ramp(t,.74,1.)
        if kind=='phone':
            hand=rotate(X,-17*lift+3*settle).to_matrix()@rotate(Z,9*lift-2*settle).to_matrix()@self.rest
            wrist=self.wrist+V((38*lift,69*lift,111*lift+16*math.sin(math.pi*lift)-10*settle))*k
        elif kind=='pen':
            slide=ramp(t,.55,.82)
            hand=rotate(Z,-6*slide+4*settle).to_matrix()@self.rest
            wrist=self.wrist+V((54*slide,14*slide+10*settle,62*lift-27*settle))*k
        elif kind=='handle':
            u=ramp(t,.435,.72)
            pause=ramp(t,.775,.985)
            pitch=rotate(X,-10*u+3*pause).to_matrix()
            self.edge=self.yaw@pitch@Matrix([-Z,X,-Y]).transposed()
            hand=self.yaw@pitch@self.yaw.transposed()@self.rest
            wrist=self.anchor+self.yaw@V((43*ramp(t,.56,.82),-4*u,54*u-13*pause))*k-hand@V(spec['center'])
        else:
            hand=self.guide
            wrist=self.food-hand@V(spec['center'])
        return wrist,hand

    def step(self,p,kind,t,frame):
        side=self.main if kind!='guide' else ('L' if self.main=='R' else 'R')
        spec=self.data[kind]
        u=ramp(t,.005 if kind=='guide' else .045,.34 if kind=='guide' else .405)
        wrist,hand=self.goal(kind,t)
        center=wrist+hand@V(spec['center'])
        axes=hand@Matrix(spec['axes']).transposed()
        for obj in self.parts[kind]:
            name=obj['hm_tool_part']
            if name in ('camera A','camera B'):
                pos=center+axes@V((0,23,61 if name=='camera A' else 46))*self.k
                self.locate(obj,pos,axes@Matrix.Rotation(math.pi/2,3,'Y'),frame)
            elif name=='speaker':
                self.locate(obj,center+axes@V((-5.,0,67))*self.k,axes,frame)
            else:
                self.locate(obj,center,self.edge if name=='kitchen blade' else axes,frame)
        wrist+=hand@V(spec['approach'])*(1-u)**2
        r=self.r
        roles=[k+'.'+side for k in ('upper_arm','forearm','hand')]
        target=self.unworld@(self.mirror@wrist*.001)
        pole=self.to_local@V((.6 if kind=='guide' else -.55,.33,-1.))
        if kind in ('guide','handle'):
            grip=alignment(*r.palm_axes(side)[:2],self.to_local@hand.col[0],self.to_local@hand.col[1])
            line=target-p.point(roles[0])
            if kind=='guide':
                swivel=41 if r.obj['hm_actor']=='male' else 42
            else:
                swivel=(48 if r.obj['hm_actor']=='male' else 46)+10*ramp(t,.435,.72)+(4 if self.main=='L' else 0)
            pole=rotate(unit(line),swivel*(1 if self.main=='R' else -1))@(line-grip@(r.point(roles[2])-r.point(roles[1])))
        miss=solve_limb(p,roles,target,pole,r.front)
        if miss>.00015*r.height:raise ValueError(f'{kind} F{frame} 手が届きません {miss/r.height:.4f}')
        p.set_delta(roles[2],p.delta(roles[1]))
        orient_hand(p,side,self.to_local@hand.col[1],self.to_local@hand.col[0])
        share_palm_twist(p,side,1.)
        curl(p,side,spec,u)
        return side

def generate(r,request):
    from animation import make_action,linearize,ensure_writable,write_rotation,sample_view
    from contact import resting_lift,fit_supports
    if not r.obj.get("white_figure") or not r.obj.get('hm_bundled_actor'):
        raise ValueError('手元の作例は同梱の白い人形用です')
    ensure_writable(r)
    scene=bpy.context.scene
    r.sole_lift=resting_lift(r)
    req=normalize({'motion':'stand'})[0]
    fps=scene.render.fps/scene.render.fps_base
    duration=3.15 if request['motion']=='kitchen_prep' else 2.8
    n=max(30,round(fps*duration/request['speed']))
    scene.frame_start,scene.frame_end=1,n+1
    scene.frame_set(1)
    table=Table(r,request,synthesize(r,req,0.)[0])
    act=make_action(r,"Motion · "+request["motion"])
    # The moving skins only. Keep the static bind mesh and vertex groups.
    for kind in table.kinds:
        side=table.main if kind!='guide' else ('L' if table.main=='R' else 'R')
        hand=scene.objects['07 · Hand.'+side]
        arm,=[m for m in hand.modifiers if m.type=='ARMATURE' and m.object==r.obj]
        arm.use_deform_preserve_volume=True
        mod=hand.modifiers.new("Motion · knuckles","CORRECTIVE_SMOOTH")
        mod.iterations=23 if r.obj['hm_actor']=='female' else 34
        mod.factor=.8
        mod.smooth_type='LENGTH_WEIGHTED'
        mod.use_pin_boundary=True
    prev={}
    meta=dict(version=2,sequence=[request],frames={},unknown=[])
    for i in range(n+1):
        frame=i+1
        t=i/n
        p,_=synthesize(r,req,t)
        p.set_delta('head',rotate(r.left,13.-(4 if table.kind=='phone' else 1)*ramp(t,.5,.82))@p.delta('head'))
        for kind in table.kinds:
            table.step(p,kind,t,frame)
        if len(table.kinds)==1:
            free='L' if table.main=='R' else 'R'
            upper='upper_arm.'+free
            p.set_delta(upper,rotate(r.front,(1 if free=='L' else -1)*5.)@p.delta(upper))
        for name in sorted(set(r.names.values())|set(p.q.keys())):
            write_rotation(r.obj.pose.bones[name],p.q.get(name,I.to_quaternion()),frame,prev)
        hip=r.obj.pose.bones[r.names['hips']]
        hip.location=p.loc[hip.name]
        hip.keyframe_insert(data_path='location',frame=frame,group=hip.name)
        meta['frames'][str(frame)]=dict(event=0,targets={},contacts=list(SIDES),motion=request["motion"],phase=t,style=1.)
    linearize(act)
    parts=[obj for group in table.parts.values() for obj in group]
    for obj in parts:linearize(obj.animation_data.action)
    meta['support_fit']=fit_supports(r,scene,meta)
    rows=[]
    for kind in table.kinds:
        side=table.main if kind!='guide' else ('L' if table.main=='R' else 'R')
        first=math.ceil(n*(.34 if kind=='guide' else .405))+1
        rows.append(dict(kind=kind,side=side,object=table.parts[kind][0].name,start=first,end=n+1))
    spec=dict(contacts=rows,objects=[o.name for o in parts+table.fixed])
    if table.kind=='handle':
        blade=table.parts['handle'][1].name
        food=table.parts['guide'][0].name
        spec['pairs']=[[blade,food]]
        spec['pairs'].extend([name,ob.name] for name in (blade,food) for ob in table.fixed)
        spec['clearance']=blade
    else:
        spec['pairs']=[[part.name,ob.name] for part in table.parts[table.kind] for ob in table.fixed]
    meta['tool_grips']=spec
    act['hm_tool_grips']=json.dumps(spec,ensure_ascii=False,separators=(',',':'))
    act['hm_metadata']=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    scene.frame_set(1)
    sample_view(r)
    return act
