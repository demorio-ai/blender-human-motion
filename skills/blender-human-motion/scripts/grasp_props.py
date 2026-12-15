"""Small, rigid, independently inspectable props. World transforms in millimetres."""
import math
import bpy
import bmesh
from mathutils import Matrix,Vector

NAVY=(.043,.089,.139)
STEEL=(.42,.52,.57)
COPPER=(.81,.38,.12)
INK=(.025,.15,.18)
PAPER=(.91,.84,.66)
WOOD=(.53,.32,.16)

def mesh(name,points,faces,colour,bevel=0.):
    data=bpy.data.meshes.new(name)
    data.from_pydata([Vector(p)*.001 for p in points],[],faces)
    data.update()
    bm=bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.normal_update()
    if bevel:
        bmesh.ops.bevel(bm,geom=[*bm.verts,*bm.edges],offset=.001*bevel,segments=4,affect='EDGES')
    bm.to_mesh(data)
    bm.free()
    obj=bpy.data.objects.new('Motion · '+name,data)
    bpy.context.scene.collection.objects.link(obj)
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*colour,1.)
    obj.data.materials.append(mat)
    obj.color=mat.diffuse_color
    obj.rotation_mode='QUATERNION'
    obj['hm_tool_part']=name
    return obj

def box(name,size,colour,bevel):
    x,y,z=Vector(size)*.5
    return mesh(name,[(i*x,j*y,k*z) for i in (-1,1) for j in (-1,1) for k in (-1,1)],
                [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)],colour,bevel)

def lathe(name,profile,colour):
    steps=48
    pts=[(r*math.cos(math.tau*i/steps),r*math.sin(math.tau*i/steps),z)
         for z,r in profile for i in range(steps)]
    quads=[(j+i,j+(i+1)%steps,j+(i+1)%steps+steps,j+i+steps)
           for j in range(0,len(pts)-steps,steps) for i in range(steps)]
    obj=mesh(name,pts,[tuple(reversed(range(steps))),*quads,tuple(range(len(pts)-steps,len(pts)))],colour)
    for f in obj.data.polygons:f.use_smooth=len(f.vertices)==4
    return obj

def disc(name,r,z0,z1,colour):
    return lathe(name,[(z0,r),(z1,r)],colour)

def place(ob,center,axes,frame=None):
    q=axes.to_quaternion()
    if ob.rotation_quaternion.dot(q)<0:q.negate()
    ob.location=Vector(center)*.001
    ob.rotation_quaternion=q
    if frame is not None:
        for key in ('location','rotation_quaternion'):ob.keyframe_insert(data_path=key,frame=frame)

def components(kind,k,left=False):
    def surface(name,profile,colour):
        return lathe(name,[(z*k,r*k) for z,r in profile],colour)
    if kind=='phone':
        phone=box('phone',(10*k,76*k,152*k),NAVY,2*k)
        front=bpy.data.materials.new('Glass')
        front.diffuse_color=(.044,.27,.34,1.)
        phone.data.materials.append(front)
        for f in phone.data.polygons:
            if f.normal.x*(-1 if left else 1)<-.998:f.material_index=1
        lenses=[]
        for suffix in ('A','B'):
            lens=surface('camera '+suffix,[(4.98,5.5),(6.4,5.5),(6.8,4.9)],STEEL)
            lens.data.materials.append(phone.data.materials[0])
            for f in lens.data.polygons:
                if f.normal.z>.999:f.material_index=1
            lenses.append(lens)
        return [phone,*lenses,box('speaker',(.9*k,15*k,2.25*k),NAVY,.4*k)]
    if kind=='pen':
        return [surface('pen',[(-43,.52),(-40,1.5),(-39,2.1),(-29,6.2),(92,6.2),(94,5.6)],INK),
                surface('end band',[(76,6.25),(80,6.25)],COPPER),
                surface('nib',[(-43.2,.5),(-39,2.18),(-29.1,6.24)],STEEL)]
    if kind=='guide':
        return [surface('vegetable',[(-146,16),(-142,19),(-112,21),(-68,22),(95,22),(97,20)],(.9,.25,.045))]
    if kind=='handle':
        blade=[(-14,76),(47,76),(48,148),(44,188),(37,211),(20,230),(2,239),(-7,241),(-14,206)]
        n=len(blade)
        pts=[(x*k,y*k,z*k) for y in (-1.3,1.3) for x,z in blade]
        faces=[tuple(range(n)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]
        return [surface('handle',[(-83,11),(-80,16),(69,16),(73,14)],NAVY),
                mesh('kitchen blade',pts,faces,STEEL,.48*k),
                surface('bolster',[(72,14),(79,14)],COPPER)]
    raise ValueError(kind)
