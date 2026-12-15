"""Rest-relative lateral contour and a native Blender correction for fresh rigs.

The sampled patch is a visual proxy. It does not estimate muscle size.
No frame handler, driver script or baked target pose is required for playback.
"""
import numpy as np
import bpy
from mathutils import Matrix
from contact import coords, transform

FIELD = "hm_flank_v1"
PATCH = "hm_flank_probe_v1"
MODIFIER = "Motion · lateral contour"
LIMIT = .45  # review threshold for the spread of the same skin, not ROM


def patches(r, points):
    """Separate anatomical sides. Keep the same rest vertices throughout the shot."""
    if not all(k in r.names for k in ("neck", "chest")):
        return {}
    origin = np.array(r.point("chest"))
    left = np.array(r.left)
    up = np.array(r.up)
    height = (np.array(r.point("neck"))-origin) @ up
    if height < 1.e-6:
        return {}
    delta = points-origin
    x, z = delta @ left, delta @ up / height
    result = {}
    for side, sign in (("L",1.),("R",-1.)):
        root, tip = "upper_arm."+side, "forearm."+side
        if root not in r.names or tip not in r.names:
            continue
        span = (np.array(r.point(root))-origin) @ left * sign
        if not .24*height < span < 2.5*height:
            continue
        # The upper arm must be distinct from the side at bind time.
        outer = (np.array(r.point(tip))-origin) @ left * sign
        if outer <= 1.15*span:
            continue
        ids = np.flatnonzero((x*sign>.46*span)&(x*sign<1.12*span)&(z>-.45)&(z<.28))
        if len(ids)<12 or np.ptp(z[ids])<.34:
            continue
        rank = int(.95*(len(ids)-1))
        ref = float(np.partition(sign*x[ids],rank)[rank])
        if ref < .62*span:
            continue
        result[side] = (ids, rank, ref, origin, sign*left, height, span)
    return result


def _ramp(x):
    v = np.clip(x,0.,1.)
    return v*v*(3.-2.*v)


def _material(r, points, regions, gain):
    # The automatic skeleton is fitted in +Z, with left in +X.
    center = np.array(r.point("chest"))
    field = np.zeros_like(points,dtype=np.float32)
    for side, sign in (("L",1.),("R",-1.)):
        _,_,radius,_,_,height,span = regions[side]
        x = (points[:,0]-center[0])*sign/span
        z = (points[:,2]-center[2])/height
        weight = (_ramp((1.98-x)/.86)*_ramp((z+1.72)/.83)*
                  _ramp((1.66-z)/.70)*_ramp(x/.42))
        width = np.clip(.79+.65*(radius/span-1.07),.64,.83)
        field[:,0] += -sign*gain*weight
        use = x>0.
        field[use,1] = span*(width+.4*(x[use]-.95))
        field[use,2] = .65*z[use]-.385
    return field


def _marker(r, role):
    # A bone child inherits the tail transform. Cancel the rest transform,
    # including its roll, so the chest marker carries the bind axes at its head.
    bone = r.obj.data.bones[r.names[role]]
    obj = bpy.data.objects.new("Motion · "+role,None)
    r.obj.users_collection[0].objects.link(obj)
    obj.parent, obj.parent_type, obj.parent_bone = r.obj, 'BONE', bone.name
    attach = bone.matrix_local @ Matrix.Translation((0.,bone.length,0.))
    obj.matrix_parent_inverse = attach.inverted() @ Matrix.Translation(bone.head_local)
    obj.empty_display_size = .008
    obj.hide_render = True
    obj.hide_select = True
    obj.hide_set(True)
    return obj


def _network(tree, markers, h, width, references):
    """Apply a continuous chest-local offset after skinning and volume smoothing."""
    for direction in ('INPUT','OUTPUT'):
        tree.interface.new_socket(name="Geometry",in_out=direction,socket_type="NodeSocketGeometry")
    rows = {}
    columns = {}
    def node(name,*args,**props):
        n = tree.nodes.new(name)
        for k,v in props.items():
            setattr(n,k,v)
        col = max([columns[a.node] for a in args if isinstance(a,bpy.types.NodeSocket)],default=-1)+1
        columns[n] = col
        n.location = ((col-5)*215,-rows.get(col,0)*345)
        rows[col] = rows.get(col,0)+1
        for i,v in enumerate(args):
            if isinstance(v,bpy.types.NodeSocket):
                tree.links.new(v,n.inputs[i])
            elif v is not None:
                n.inputs[i].default_value = v
        return n
    def math(op,*args):return node('ShaderNodeMath',*args,operation=op).outputs[0]
    def ramp(a,x,y):
        return node('ShaderNodeMapRange',a,x,y,0.,1.,interpolation_type='SMOOTHSTEP',clamp=True).outputs[0]
    def info(obj):return node('GeometryNodeObjectInfo',obj,transform_space='RELATIVE').outputs
    def split(v):return node("ShaderNodeSeparateXYZ",v).outputs
    def product(x,y):return math("MULTIPLY",x,y)
    def sub(x,y):return math("SUBTRACT",x,y)
    geometry = node('NodeGroupInput').outputs["Geometry"]
    matrix = info(markers[0])["Transform"]
    inverse = node('FunctionNodeInvertMatrix',matrix).outputs["Matrix"]
    def local(p):
        return split(node("FunctionNodeTransformPoint",p,inverse).outputs[0])
    x,_,z = local(node("GeometryNodeInputPosition").outputs[0])
    signed,edge,bind = split(node('GeometryNodeInputNamedAttribute',FIELD,data_type='FLOAT_VECTOR').outputs[0])
    # A separate elbow signal for each side protects the opposite resting arm.
    probes = node('GeometryNodeInputNamedAttribute',PATCH,data_type='FLOAT').outputs[0]
    lift = []
    for reference,marker,sign in zip(references,markers[1:],(1.,-1.)):
        selected = math('GREATER_THAN',product(probes,sign),.5)
        mean = node('GeometryNodeAttributeStatistic',geometry,selected,product(x,sign),
                    data_type='FLOAT',domain='POINT').outputs['Mean']
        # An elevated arm alone must never narrow the character. Activate
        # only while this side's material really spreads away from the spine.
        growth = ramp(mean,1.045*reference,1.38*reference)
        lift.append(product(growth,ramp(local(info(marker)["Location"])[2],.78*h,1.52*h)))
    side = math("LESS_THAN",signed,0.)
    active = node("GeometryNodeSwitch",side,lift[1],lift[0],input_type='FLOAT').outputs[0]
    height = math("ADD",bind,product(.35/h,z))
    taper = sub(1.,ramp(height,-.24,.78))
    # Quadratic onset, then constant slope to avoid a sharp seam at the ribs.
    excess = math("MAXIMUM",0.,sub(product(x,math("SIGN",math("MULTIPLY",-1.,signed))),edge))
    knee = .32*width
    curve = math("MINIMUM",knee,excess)
    offset = math("ADD",sub(excess,curve),product(.5/knee,product(curve,curve)))
    amount = product(product(active,signed),product(taper,offset))
    vec = node("ShaderNodeCombineXYZ",amount,0.,0.).outputs[0]
    shift = node("FunctionNodeTransformDirection",vec,matrix).outputs[0]
    out = node("GeometryNodeSetPosition",geometry,True,None,shift).outputs[0]
    node("NodeGroupOutput",out)


def attach(r, mesh, gain=.63):
    if (not r.obj.get("hm_auto_rig") or mesh.data.attributes.get(FIELD)
            or mesh.data.attributes.get(PATCH) or mesh.modifiers.get(MODIFIER)):
        raise ValueError("輪郭調整は新規の自動リグ専用です")
    points = transform(r.obj.matrix_world.inverted()@mesh.matrix_world,coords(mesh.data))
    regions = patches(r,points)
    if len(regions)!=2:
        return
    material = _material(r,points,regions,gain)
    tree = bpy.data.node_groups.new(MODIFIER,'GeometryNodeTree')
    markers = []
    try:
        attr = mesh.data.attributes.new(FIELD,'FLOAT_VECTOR','POINT')
        attr.data.foreach_set('vector',material.ravel())
        tags = np.zeros(len(points),dtype=np.float32)
        references = []
        for side,sign in (("L",1.),("R",-1.)):
            ids,_,_,origin,axis,_,_ = regions[side]
            tags[ids] = sign
            references.append(float(np.mean((points[ids]-origin) @ axis)))
        mesh.data.attributes.new(PATCH,'FLOAT','POINT').data.foreach_set("value",tags)
        for role in ('chest','forearm.L','forearm.R'):
            markers.append(_marker(r,role))
        _network(tree,markers,regions['L'][5],(regions['L'][6]+regions['R'][6])*.5,references)
        mod = mesh.modifiers.new(MODIFIER,'NODES')
        mod.node_group = tree
        bpy.context.view_layer.update()
    except Exception:
        detach(mesh,(tree,markers))
        raise
    return tree,markers


def detach(mesh,resources):
    tree, markers = resources
    mod = mesh.modifiers.get(MODIFIER)
    if mod and mod.node_group == tree:
        mesh.modifiers.remove(mod)
    for name in (FIELD,PATCH):
        attr = mesh.data.attributes.get(name)
        if attr:
            mesh.data.attributes.remove(attr)
    if not tree.users:
        bpy.data.node_groups.remove(tree)
    for target in markers:
        bpy.data.objects.remove(target,do_unlink=True)
    bpy.context.view_layer.update()


def fingerprint(mesh, put, digest):
    """Include the corrective material, connected sockets and anchor bindings."""
    attr = mesh.data.attributes.get(FIELD)
    if attr and attr.data_type=='FLOAT_VECTOR' and attr.domain=='POINT':
        values = np.empty(len(attr.data)*3,dtype=np.float32)
        attr.data.foreach_get("vector",values)
        digest.update(values.tobytes())
    tag = mesh.data.attributes.get(PATCH)
    if tag and tag.data_type=='FLOAT' and tag.domain=='POINT':
        values = np.empty(len(tag.data),dtype=np.float32)
        tag.data.foreach_get("value",values)
        digest.update(values.tobytes())
    for mod in mesh.modifiers:
        tree = getattr(mod,'node_group',None)
        if not tree or not tree.name.startswith(MODIFIER):
            continue
        def binding(value):
            if isinstance(value,bpy.types.Object):
                return [value.name,value.parent.name if value.parent else None,value.parent_type,
                        value.parent_bone,[list(x) for x in value.matrix_parent_inverse],
                        [list(x) for x in value.matrix_basis]]
            if isinstance(value,(float,bool,int,str)) or value is None:
                return value
            return str(value)
        for n in tree.nodes:
            put([n.name,n.bl_idname,n.mute,getattr(n,'operation',None),
                 getattr(n,'interpolation_type',None),getattr(n,'transform_space',None),
                 [binding(s.default_value) for s in n.inputs if not s.is_linked and s.enabled
                  and hasattr(s,"default_value")]])
        put(sorted((a.from_node.name,a.from_socket.identifier,a.to_node.name,a.to_socket.identifier)
                   for a in tree.links))
