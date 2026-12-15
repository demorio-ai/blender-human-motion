"""A skin-based grasp for the opposing side faces of an upright, translating box."""
from collections import defaultdict

import numpy as np

FINGERS=("index","middle","ring","pinky")
ZONES=("palm","thumb",*FINGERS)


def sample(solver,parts,t,side):
    """Evaluate the actual posed hand in a wrist-centred metric coordinate system."""
    import bpy
    from contact import coords,transform
    from rig import IDENTITY
    r=solver.r
    p,_=solver.pose(t)
    for name in set(r.names.values())|p.q.keys():
        pb=r.obj.pose.bones[name]
        q=p.q.get(name,IDENTITY)
        if pb.rotation_mode=="QUATERNION":pb.rotation_quaternion=q
        elif pb.rotation_mode=="AXIS_ANGLE":pb.rotation_axis_angle=(q.angle,*q.axis)
        else:pb.rotation_euler=q.to_euler(pb.rotation_mode)
    r.obj.pose.bones[r.names["hips"]].location=p.loc[r.names["hips"]]
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    w=np.asarray(r.obj.matrix_world@p.point("hand."+side))
    basis=np.array([solver.direction(v) for v in ((1 if side=="R" else -1,0,0),(0,1,0),(0,0,1))])
    scale=bpy.context.scene.unit_settings.scale_length*1000
    stacks=defaultdict(list)
    for ob,pool in parts:
        if "hand."+side not in pool:continue
        ev=ob.evaluated_get(graph)
        if len(ev.data.vertices)!=len(ob.data.vertices):
            raise ValueError("手の頂点構成が変わるため箱に合わせられません "+ob.name)
        raw=coords(ev.data)
        for key in ZONES:
            ids=pool.get(key+"."+side)
            if ids is not None:
                stacks[key].append(((transform(ev.matrix_world,raw[ids])-w)@basis.T)*scale)
    missing=set(ZONES)-set(stacks)
    if missing:raise ValueError("握りを測る手のウェイトが不足 "+side+" "+str(sorted(missing)))
    return {key:np.concatenate(points) for key,points in stacks.items()}


def fit(solver,parts,cue):
    """Solve once at mid-hold, then keep the contact local to the moving box."""
    import bpy
    from study import channels,sign
    from mathutils import Vector
    role=cue["part"]
    s=role[-1]
    t=(cue["from"]+cue["to"])*.5
    tr=solver.data["tracks"][role]
    size=solver.data["objects"][cue["object"]]["size"]
    mm=solver.b.scale*bpy.context.scene.unit_settings.scale_length*1000
    grip=solver.grasps[role]
    # Turn the hand inward when an open bind leaves the pads far from the
    # tangent. Do not force a naturally curled hand through a straight pose.
    grip["curls"].update(dict.fromkeys(FINGERS,0.))
    initial=sample(solver,parts,t,s)
    margin=initial["palm"][:,0].max()-max(initial[k][:,0].max() for k in FINGERS)
    grip["yaw"]=min(.116,max(-.046,float(margin-4)*.0055-.046))
    if solver.b.bundled:
        # Orient the thenar pad without turning all of the phalanges into the
        # wall. Each bind pose was fitted against its finite side and top.
        # Lower the index pad slightly so it follows the side instead of
        # grazing the top edge while the thumb is seated on the lid.
        if solver.b.small:grip.update(yaw=-.125,roll=.068,spread=-12.,rise=-.075)
        else:grip.update(yaw=.152,roll=.075,spread=14.)
    lo,hi=dict.fromkeys(FINGERS,0.),dict.fromkeys(FINGERS,.31)
    lo["thumb"],hi["thumb"]=.015,.50
    # Do not close on the thumb. Fit each of the other fingers against the
    # palm's tangent plane. A hold outside the finite face is caught in audit.
    for _ in range(11):
        grip["curls"].update({k:(lo[k]+hi[k])*.5 for k in ZONES[1:]})
        zones=sample(solver,parts,t,s)
        tangent=zones["palm"][:,0].max()
        for k in FINGERS:
            margin=zones[k][:,0].max()-tangent
            (lo if margin<0 else hi)[k]=grip["curls"][k]
        # Close the thumb until its distal pad also reaches the upper plane.
        thumb=zones["thumb"]
        edge=tangent+.55
        overhang=thumb[:,0].max()-edge
        proximal=thumb[(thumb[:,0]>edge-1.1)&(thumb[:,0]<edge+overhang*.40),2]
        distal=thumb[thumb[:,0]>edge+overhang*.65,2]
        if overhang<4 or not len(proximal) or not len(distal):
            raise ValueError("親指の付け根と先端を箱の上端に合わせられません "+role)
        (lo if distal.min()-proximal.min()>.5 else hi)["thumb"]=grip["curls"]["thumb"]
    dx=float(tangent)+.55
    thumb=zones["thumb"]
    above=thumb[thumb[:,0]>dx-1.1,2]
    if not len(above):raise ValueError("親指が箱の上端に届きません "+role)
    top=float(above.min())-.85
    base=Vector(channels(t,tr["path"]))
    offset=Vector((sign(s)*(size[0]/2+dx/mm)-base.x,0,size[2]/2-top/mm-base.z))
    if offset.length*mm>cue["fit_mm"]:
        raise ValueError("箱への調整量が fit_mm を超えます "+role)
    grip["offset"]=list(offset)


def paired(planes):
    """Recognise older two-sided locked holds, even without the new authoring tag."""
    hands={c["role"]:c for c in planes.values() if c.get("role") in ("hand.L","hand.R") and c.get("object") and c.get("lock")}
    if len(hands)==2:
        l,r=hands["hand.L"],hands["hand.R"]
        if l["object"]==r["object"] and np.dot(l["normal"],r["normal"])<-.999:
            return hands
    return {}


def side_face(cue,ev):
    if ev is None or len(ev.data.vertices)!=8 or len(ev.data.polygons)!=6:return False
    axis=np.asarray(ev.matrix_world.to_3x3().col[0])
    length=np.linalg.norm(axis)
    sign=1 if cue["role"]=="hand.L" else -1
    return length>1e-7 and np.dot(axis/length,cue["normal"])*sign>=.999


def probe(cue,ev,stacks,metres):
    """Only claim side distances for a real cuboid, never a generic mesh's bounds."""
    from contact import transform,coords
    if not side_face(cue,ev):return None
    verts=coords(ev.data)
    low,high=verts.min(0),verts.max(0)
    if np.any(high-low<1e-7) or not np.all((verts==low)|(verts==high)) or len(np.unique(verts,axis=0))!=8:
        return None
    if not all(k in stacks for k in ZONES):return None
    center=.5*(low+high)
    scale=np.asarray(ev.matrix_world.to_scale())*(1000*metres)
    if np.any(scale<=0):return None
    inv=ev.matrix_world.inverted_safe()
    zones={k:(transform(inv,np.concatenate(stacks[k]))-center)*scale for k in ZONES}
    sign=1 if cue["role"]=="hand.L" else -1
    return measure(zones,(high-low)*.5*scale,sign)


def side_distances(points,half,sign):
    """Points in local mm. Include both ends and height of the finite side."""
    outside=np.maximum(np.abs(points)-half,0.)
    outside[:,0]=points[:,0]*sign-half[0]
    return np.linalg.norm(outside,axis=1)


def measure(zones,half,sign):
    distances={k:float(side_distances(zones[k],half,sign).min()) for k in ("palm",*FINGERS)}
    # The thumb may rest on the upper face or against the same side's rim.
    thumb=zones["thumb"]
    top=np.maximum(np.abs(thumb)-half,0.)
    top[:,2]=thumb[:,2]-half[2]
    distances["thumb"]=float(min(np.linalg.norm(top,axis=1).min(),side_distances(thumb,half,sign).min()))
    # Check the inner third of the thumb over the lid separately from the rim.
    inset=half[0]-sign*thumb[:,0]
    tip=inset>=max(0.,inset.max()*.65)
    top[:,0]=np.maximum(top[:,0],4.-inset)
    distances["thumb_top"]=float(np.linalg.norm(top[tip],axis=1).min()) if tip.any() else float(np.linalg.norm(top,axis=1).min())
    return distances
