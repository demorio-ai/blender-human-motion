"""Fit the pressure surface independently for each finger on the posed skin."""
from rig import rotate,clamp
from box_grip import sample,ZONES
from mathutils import Vector
import numpy as np


def shape(p,s,angles,w):
    hand="hand."+s
    along,palm,_=p.rig.palm_axes(s)
    axis=p.delta(hand)@along.cross(palm)
    for k,a in angles.items():
        link=k+"1."+s
        if link in p.rig.names:
            turn=axis
            if k=="thumb":turn=(p.delta(hand)@along)*(1 if s=="R" else -1)
            p.set_delta(link,rotate(turn,a*w)@p.delta(link))
    # Spread and gentle extension are separate. Sharing the clearance between
    # two links avoids folding the thumb web or levering up all four fingers.
    if p.rig.obj.get("white_figure") and p.rig.obj.get("hm_bundled_actor"):
        for i,angle in ((1,3.),(2,4.)):
            link="thumb"+str(i)+"."+s
            if link in p.rig.names:
                p.set_delta(link,rotate(axis,-angle*w)@p.delta(link))


def fit(solver,parts,cue,ident):
    import bpy
    from study import channels,sign
    role=cue["part"]
    s=role[-1]
    t=(cue["from"]+cue["to"])*.5
    normal=Vector(cue["normal"]).normalized()
    toward=np.asarray((normal.x*sign(s),-normal.y,-normal.z))
    tr=solver.data["tracks"][role]
    mm=solver.b.scale*bpy.context.scene.unit_settings.scale_length*1000
    def measure():
        return {k:float((pts@toward).max()) for k,pts in sample(solver,parts,t,s).items()}
    if role not in solver.flat:
        # Move the base of each digit toward the palm tangent while retaining
        # its authored interphalangeal curve. Never drive depth from the thumb.
        angles=solver.flat[role]=dict.fromkeys(ZONES[1:],0.)
        lo=dict.fromkeys(angles,-16.);hi=dict.fromkeys(angles,30.)
        # Abduct around the long axis. Folding the web against the palm
        # instead stretches the first metacarpal on skinned hands.
        lo["thumb"]=0.;hi["thumb"]=54.
        for _ in range(12):
            angles.update({k:(lo[k]+hi[k])/2 for k in angles})
            d=measure()
            for k in angles:
                low=d[k]<d["palm"]+.6
                if k=="thumb":low=d[k]>d["palm"]+1.0
                (lo if low else hi)[k]=angles[k]
    depth=measure()
    world=Vector(channels(t,tr["path"]))+solver.position(tr.get("space"),t)+Vector(tr.get("offset",(0,0,0)))
    base=solver.position(cue.get("object"),t)+Vector(cue["point"])
    offset=max(depth.values())+.38-(world-base).dot(normal)*mm
    solver.fit[ident]=clamp(offset,-cue["fit_mm"],cue["fit_mm"])/mm
