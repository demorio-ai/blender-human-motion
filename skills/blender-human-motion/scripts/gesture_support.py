"""Weight transfer before the hands are constrained. Parameters describe acting, not medical limits."""
import math
from rig import SIDES, clamp, rotate
from standing import upright
from performance import phase

MOTIONS=frozenset(("point","reach","think","cross","spread","shrug","nod","tilt","hold",
                   "head_hold","confused","angry","fidget","palm_down","face_hand","pinch","open","fist"))


def response(kind,t):
    """Load side, advance, sink in body heights. Pitch, turn and roll in degrees."""
    def move(a,b):
        x=clamp((t-a)/(b-a),0.,1.)
        return x*x*x*(10+x*(6*x-15))
    def pulse(a,b,c):
        return move(a,b)*(1-move(b,c))

    if kind=="point":
        load=move(.015,.4)
        stop=pulse(.23,.47,.7)
        return .012*load,.011*load+.003*stop,.001*stop,2*load,-5*load,load
    if kind=="reach":
        load=move(.02,.46)
        extend=move(.09,.67)
        settle=pulse(.32,.65,.91)
        return .016*load,.023*load,.002*settle,4*extend+1.4*settle,-6*extend,1.4*load
    if kind=="think":
        shift=move(.04,.64)
        consider=move(.42,.88)
        return -.019*shift,-.004*shift+.004*consider,.001*consider,1.9*consider,0,-1.2*shift
    if kind=="cross":
        settle=move(.3,.78)
        clear=pulse(.045,.31,.73)
        return -.015*settle,-.009*settle+.003*clear,.001*settle,1.4*clear,0,-1.1*clear
    if kind=="spread":
        opening=move(.11,.69)
        gather=pulse(.015,.21,.60)
        return -.007*opening,.010*opening-.005*gather,.002*gather,1.8*gather-opening,0,.8*opening
    if kind=="shrug":
        rise=move(.08,.45)
        release=move(.53,.92)
        return .008*release,-.007*rise+.005*release,.002*release,2*rise-1.6*release,0,-1.35*rise
    if kind=="nod":
        dip=pulse(.06,.36,.69)
        recover=pulse(.51,.72,.99)
        return .002*recover,.005*dip-.001*recover,.0015*dip,0,0,0
    if kind=="tilt":
        listen=move(.06,.56)
        return -.010*listen,.004*move(.27,.86),.001*listen,0,0,-1.8*listen
    if kind=="hold":
        # Approach the handle before taking the weight, keep the object target in world space.
        grasp=move(.37,.82)
        approach=pulse(.04,.38,.74)
        return .006*approach-.005*grasp,.010*approach,.002*grasp,1.5*approach,0,0
    if kind=="head_hold":
        fold=move(.11,.74)
        brace=pulse(.04,.24,.5)
        return -.006*fold,-.014*fold+.003*brace,.006*fold,0,0,0
    if kind=="confused":
        check=pulse(.025,.31,.63)
        other=move(.36,.84)
        return .011*check-.009*other,-.004*other,.002*check,0,0,1.4*(check-other)
    if kind=="angry":
        brace=pulse(.015,.17,.38)
        step=move(.14,.54)
        return .010*step,.014*step-.007*brace,.004*step+.003*brace,0,-2*step,0
    if kind=="fidget":
        # Small finger play is not a full body gesture.
        settle=move(.21,.86)
        return -.0035*settle,.001*pulse(.1,.42,.8),.0006*settle,0,0,0
    if kind=="palm_down":
        press=move(.32,.81)
        return .008*move(.04,.51),.009*press,.003*press,1.6*press,0,0
    if kind=="face_hand":
        clear=move(.05,.41)
        examine=move(.45,.89)
        return -.009*clear,-.006*clear+.004*examine,.0008*examine,1.6*examine,0,0
    if kind=="pinch":
        focus=move(.09,.52)
        catch=pulse(.43,.66,.89)
        return .004*focus,.006*focus-.002*catch,.001*catch,2*focus,0,0
    if kind=="open":
        release=move(.20,.76)
        return -.005*release,.005*move(.03,.54),0,0,0,.6*release
    if kind=="fist":
        tighten=move(.14,.49)
        release=move(.6,.88)
        return .007*tighten,-.005*tighten+.003*release,.002*tighten,0,0,0
    raise ValueError(kind)


def available(r,req):
    return (r.obj.get("white_figure") and r.obj.get("hm_bundled_actor")
            and req["motion"] in MOTIONS and not req.get("overlay")
            and req.get("movement_reference","auto")=="auto")


def apply(p,req,t,delivery):
    r=p.rig
    sign=1 if req["side"]=="L" else -1
    kind=req["motion"]
    gain=req["intensity"]*(.85+.15*req["style"])
    gain*={"calm":.9,"tense":1.05}.get(req["emotion"],1.)
    x,y,z,pitch,turn,roll=response(kind,phase(t,delivery))
    # Rest ribcage and shoulder offset depend on the figure. Preserve the
    # authored relative head, shoulder and arm action while changing support.
    base,goals=upright(r,req,t,0,delivery)
    rotations={role:p.delta(role).copy() for role in ("hips","spine","chest","neck","head","clavicle.L","clavicle.R")}
    for role,original in rotations.items():
        p.set_delta(role,base.delta(role) @ original)
    chest=p.delta("chest")
    change=rotate(r.up,sign*turn*gain) @ rotate(r.front,sign*roll*gain) @ rotate(r.left,pitch*gain)
    p.set_delta("chest",change @ chest)
    if kind=="shrug":
        release=clamp((t-.53)/.39,0,1)
        for s in SIDES:
            role="clavicle."+s
            angle=(1 if s=="R" else -1)*6*release**2*(3-2*release)*gain
            p.set_delta(role,rotate(r.front,angle) @ p.delta(role))
    offset=base.point("hips")-r.point("hips")
    # The neutral stance rests on the left leg. Do not hide a right-side
    # transfer in that existing offset. Keep both ankles stationary throughout.
    offset-=r.left*(.014*r.height)
    offset+=r.vec(sign*x,y,-z)*gain*r.height
    p.offset_hips(offset)
    inset=.00024*r.height
    goals={s:point+r.up*inset for s,point in goals.items()}
    limits=[]
    for s in SIDES:
        a,b,c=[role+"."+s for role in ("thigh","shin","foot")]
        l,u=(r.point(b)-r.point(a)).length,(r.point(c)-r.point(b)).length
        span2=l*l+u*u+2*l*u*math.cos(math.radians(5))
        delta=p.point(a)-goals[s]
        vertical=delta.dot(r.up)
        limits.append(math.sqrt(max(0,span2-(delta-r.up*vertical).length_squared))-vertical)
    # Smooth minimum avoids a hard vertical corner on changing the loaded leg.
    k=.001*r.height
    drop=-k*math.log(1+sum(math.exp(-min(50,a/k)) for a in limits))
    p.offset_hips(offset+r.up*drop)
    return goals
