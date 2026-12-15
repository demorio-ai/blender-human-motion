import math
import bpy
from mathutils import Vector


def default_cup(r,side,name="Motion Cup",reuse=True):
    old=bpy.context.scene.objects.get(name)
    if reuse and old and old.get("hm_cup_side")==side and old.get("hm_stand","") in bpy.context.scene.objects:return old
    s=1 if side=="L" else -1
    H=r.height
    center=r.point("hips")+r.vec(s*.115,.17,.16)*H
    world_height=(r.obj.matrix_world.to_3x3() @ (r.up*H)).length
    vertices=[]; faces=[]
    profile=[(.001,-.034),(.023,-.034),(.025,.035),(.022,.035),(.020,-.030),(.001,-.030)]
    for radius,z in profile:
        for i in range(40):
            a=math.tau*i/40
            vertices.append((radius*world_height*math.cos(a),radius*world_height*math.sin(a),z*world_height))
    for j in range(len(profile)-1):
        for i in range(40):
            n=(i+1)%40
            faces.append((40*j+i,40*j+n,40*(j+1)+n,40*(j+1)+i))
    faces.append(tuple(reversed(range(40))))
    faces.append(tuple(40*(len(profile)-1)+i for i in range(40)))
    mesh=bpy.data.meshes.new("Cup")
    mesh.from_pydata(vertices,[],faces); mesh.update()
    obj=bpy.data.objects.new(name,mesh); bpy.context.scene.collection.objects.link(obj)
    obj.location=r.obj.matrix_world @ center
    obj.color=(.15,.34,.30,1)
    obj["hm_cup_side"]=side
    if reuse:place_stand(obj,world_height,False)
    return obj


def place_stand(cup,height,low,plinth=False):
    """Give the prop a visible support, its top coincident with the cup base."""
    pos=cup.location
    z=pos.z-.034*height
    if z<=0:raise ValueError("見本のコップを置く床の高さを確認してください")
    if plinth:
        # A narrow pedestal gives both the knee and the encircling little
        # finger room. Match the support height to the unmodified cup base.
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=.022*height,depth=z,location=(pos.x,pos.y,z*.5))
        support=bpy.context.object
    elif low:
        bpy.ops.mesh.primitive_cube_add(size=1,location=(pos.x,pos.y,z*.5))
        support=bpy.context.object
        support.dimensions=(.19*height,.15*height,z)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=40,radius=.021*height,depth=z,location=(pos.x,pos.y,z*.5))
        support=bpy.context.object
    support.name="Pickup stand" if low else "Cup stand"
    support.color=(.18,.27,.25,1)
    cup["hm_stand"]=support.name


def default_chair(r,seat):
    old=bpy.context.scene.objects.get("Motion Chair")
    if old: return old
    world=r.obj.matrix_world
    basis=world.to_3x3()
    h=(basis @ (r.up*r.height)).length
    center=world @ seat
    up=Vector((0,0,1))
    front=basis @ r.front
    front.z=0
    if front.length<1e-6: front=(basis @ r.left).cross(up)
    front.normalize()
    left=up.cross(front)
    vertices=[]; faces=[]
    def board(x,y,z,w,d,t):
        start=len(vertices)
        for dz in (-1,1):
            for dy,dx in ((-1,-1),(-1,1),(1,1),(1,-1)):
                vertices.append(left*(x+dx*w/2)+front*(y+dy*d/2)+up*(z+dz*t/2))
        for ids in ((0,1,2,3),(7,6,5,4),(4,5,1,0),(5,6,2,1),(6,7,3,2),(7,4,0,3)):
            faces.append(tuple(start+i for i in ids))
    board(0,0,-.013*h,.27*h,.24*h,.026*h)
    height=max(.08*h,center.z)
    for x in (-.108,.108):
        for y in (-.095,.095): board(x*h,y*h,-height/2,.022*h,.022*h,height)
    board(0,-.115*h,.105*h,.26*h,.022*h,.21*h)
    mesh=bpy.data.meshes.new("Chair")
    mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new("Motion Chair",mesh);bpy.context.scene.collection.objects.link(obj)
    obj.location=center
    bevel=obj.modifiers.new("Soft edges","BEVEL");bevel.width=.004*h;bevel.segments=3
    obj.color=(.21,.30,.28,1)
    return obj


def default_pickup(r,side,calibrated=False):
    """Place a light cup on a low support, both inside the reference scene."""
    lifted = default_cup(r,side,"Motion Pickup",reuse=False)
    h = r.height
    side_sign = 1 if side=="L" else -1
    offset=.144 if calibrated and r.obj.get("hm_actor")=="male" else .13
    low = r.point("hips")+r.vec(side_sign*offset,.13,-.12)*h
    lifted.location = r.obj.matrix_world @ low
    world_height=(r.obj.matrix_world.to_3x3() @ (r.up*h)).length
    place_stand(lifted,world_height,True,calibrated)
    return lifted
