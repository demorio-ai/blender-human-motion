import json
from pathlib import Path
import bpy
from mathutils import Quaternion, Vector
from controls import ease, foot_lock, synthesize,cup_pad
from props import default_cup,default_chair,default_pickup
from clips import retarget,contact_plan
from legs import fit_generated_stance, project_leg
from intent import HOME, LIBRARY
import performance
import phrasing
from rig import DIGITS, IDENTITY, SIDES, ZERO, Pose, Rig


def open_scene(path, armature=None, mapping=None, model="male"):
    if path:
        path = Path(path).absolute()
        if not path.is_file(): raise FileNotFoundError(path)
        if path.suffix.lower()!=".blend": raise ValueError("入力には .blend を指定してください")
        actor_file=path
    elif model in ("female","male","white-female","white-male"):
        suffix="-base.blend" if model.startswith("white-") else "-clothed.blend"
        actor_file=HOME/"assets"/(model+suffix)
    else:
        raise ValueError("同梱モデルはfemale / male / white-female / white-male を指定してください")
    if bpy.ops.wm.open_mainfile(filepath=str(actor_file),load_ui=False,use_scripts=False)!={"FINISHED"}:
        raise RuntimeError("モデルを開けなかったため処理を中止しました")
    if path:
        from action_guard import require_compatible_file
        require_compatible_file()
    choices = [o for o in bpy.context.scene.objects if o.type=="ARMATURE" and (not armature or o.name==armature)]
    if not armature and len(choices)==2:
        # Only a visible evaluated FK copy paired with its hidden source may
        # be re-opened without a selection. A stale primary flag is not enough.
        for dup,src in (choices,choices[::-1]):
            if (dup.get("hm_primary") and dup.get("hm_source_rig")==src.name
                    and not dup.hide_get() and not dup.hide_render
                    and src.hide_get() and src.hide_render and dup.name!=src.name):
                choices=[dup]
                break
    if len(choices)!=1: raise ValueError("対象を --armature で指定してください。候補 "+str([o.name for o in bpy.context.scene.objects if o.type=="ARMATURE"]))
    if not path:
        choices[0]["hm_actor"]=model.removeprefix("white-")
        choices[0]["hm_bundled_actor"]=True
        if choices[0]["hm_actor"]=="male": choices[0]["hm_sample"] = True
        if model in ("white-female","female") and not choices[0].get("hm_leg_profile"):
            from legs import REFERENCE
            # This is the mechanical zero of the freshly loaded FK skeleton.
            # Do not assign this calibration to arbitrary imported character rigs.
            choices[0]["hm_leg_profile"]=json.dumps(dict(REFERENCE,label="White FK · rest-pose mechanical zero" if model=="white-female" else "Bundled FK · rest-pose mechanical zero"))
    rig=Rig(choices[0],mapping)
    if not path and model=="white-female":
        # The mannequin has a separate spherical wrist. Its distal shell was
        # still skinned to the forearm, dragging the thenar pad during a lock.
        # Reassign that influence only on the freshly loaded bundled shell.
        for side in ("L","R"):
            hand=bpy.context.scene.objects["07 · Hand."+side]
            fore=hand.vertex_groups[rig.names["forearm."+side]]
            palm=hand.vertex_groups[rig.names["hand."+side]]
            transfers=[(v.index,g.weight) for v in hand.data.vertices for g in v.groups
                       if g.group==fore.index and g.weight>0]
            for vid,weight in transfers:palm.add([vid],weight,"ADD")
            if transfers:fore.remove([i for i,_ in transfers])
    return rig




def make_action(r, name):
    data = r.obj.animation_data_create()
    if data.action: data.action.use_fake_user = True
    action = bpy.data.actions.new(name)
    data.action = action
    action.use_fake_user = True
    return action


def curves(action, slot=None):
    if action.is_action_layered:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if slot is None or bag.slot_handle==slot.handle:
                        yield from bag.fcurves
    else:
        yield from action.fcurves


def linearize(action, paths=None, span=None, slot=None):
    for curve in curves(action,slot):
        if paths is not None and curve.data_path not in paths: continue
        for key in curve.keyframe_points:
            if span is None or span[0]<=key.co.x<=span[1]:
                key.interpolation = "LINEAR"


def ease_fast_channels(r,action,meta):
    """Cubic tangents on the authored locomotion and reaching arcs.
    Only between consecutive timestamps in the same event. A later sole
    constraint may insert intermediate keyframes to preserve support.
    """
    names={r.names.get(part+"."+s):part for s in SIDES for part in ("forearm","shin","thigh","foot")}
    # Preserve the wrist arc and local finger channels through the closing
    # interval of the supplied pickup. Leave imported targets untouched.
    reach_parts=("upper_arm","hand",*(d+str(i) for d in DIGITS for i in range(1,4)))
    names.update({r.names.get(part+"."+s):"pickup" for s in SIDES for part in reach_parts})
    paths={r.obj.pose.bones[n].path_from_id("rotation_quaternion"):part for n,part in names.items() if n}
    for c in curves(action):
        if c.data_path not in paths:continue
        f=c.keyframe_points
        vals=[p.co.copy() for p in f]
        for i in range(1,len(vals)-2):
            key=meta["frames"].get(str(int(vals[i].x)),{})
            move=key.get("motion")
            part=paths[c.data_path]
            if part=="pickup":
                if not key.get("calibrated_pickup"):continue
            elif move not in ("pick","walk","run") or (move=="pick")!=(part=="forearm"):continue
            if not all(meta["frames"].get(str(int(v.x)),{}).get("event")==key["event"] for v in vals[i-1:i+3]):continue
            start,end=f[i],f[i+1]
            start.interpolation="BEZIER"
            start.handle_right_type="FREE"
            end.handle_left_type="FREE"
            start.handle_right=vals[i]+(vals[i+1]-vals[i-1])/6
            end.handle_left=vals[i+1]-(vals[i+2]-vals[i])/6
        c.update()


def write_rotation(bone, q, frame, prev):
    q = q.normalized()
    last = prev.get(bone.name)
    if last is not None: q.make_compatible(last)
    prev[bone.name] = q.copy()
    if bone.rotation_mode=="QUATERNION":
        bone.rotation_quaternion = q
        prop = "rotation_quaternion"
    elif bone.rotation_mode=="AXIS_ANGLE":
        axis,angle = q.to_axis_angle()
        bone.rotation_axis_angle = (angle,*axis)
        prop = "rotation_axis_angle"
    else:
        bone.rotation_euler = q.to_euler(bone.rotation_mode,bone.rotation_euler)
        prop = "rotation_euler"
    bone.keyframe_insert(data_path=prop,frame=frame,group=bone.name)
    return bone.path_from_id(prop)


def ensure_writable(r):
    r.require(["hips","head",*(k+"."+s for k in ("thigh","shin","foot","upper_arm","forearm","hand") for s in SIDES)])
    ad = r.obj.animation_data
    if r.constraints or (ad and (ad.drivers or any(not t.mute and len(t.strips) for t in ad.nla_tracks))):
        raise ValueError("有効な制約・ドライバー・NLAがあります。mapで確認し、独立したFK複製に変換する場合は --bake-controls を指定してください")
    if r.obj.matrix_world.to_3x3().determinant()<=0:
        raise ValueError("負スケールのリグは複製で座標系を適用してから対応を確認してください")


def fk_bridges(r):
    """Passive ancestors within a resolved FK chain, keyed by the outgoing Action.

    The solver evaluates these links at bind rotation. Assigning a new Action in
    Blender otherwise leaves the old bend on unkeyed ancestors such as spine_02.
    Never reset a control, a root, or an unverified static offset.
    """
    mapped=set(r.names.values())
    bridges=set()
    for name in mapped:
        parent=r.parents[name]
        chain=[]
        while parent and parent not in mapped:
            chain.append(parent)
            parent=r.parents[parent]
        if parent:bridges.update(chain)
    if not bridges:return []
    ad=r.obj.animation_data
    channels={(c.data_path,c.array_index) for c in curves(ad.action,ad.action_slot)
              if not c.mute} if ad and ad.action else set()
    result=[]
    for name in sorted(bridges):
        pb=r.obj.pose.bones[name]
        prop,size={"QUATERNION":("rotation_quaternion",4),"AXIS_ANGLE":("rotation_axis_angle",4)}.get(
            pb.rotation_mode,("rotation_euler",3))
        animated=any((pb.path_from_id(prop),i) in channels for i in range(size))
        loc,q,scale=pb.matrix_basis.decompose()
        if not animated and q.to_exponential_map().length<1.e-5 and loc.length<r.height*1.e-6 and (scale-Vector((1,1,1))).length<1.e-5:
            continue
        if (name in r.helper or loc.length>r.height*1.e-6 or (scale-Vector((1,1,1))).length>1.e-5
                or not all((pb.path_from_id(prop),i) in channels for i in range(size))):
            raise ValueError("中間ボーンの初期変形を確認し、独立したFK複製で生成してください "+name)
        result.append(name)
    return result


def action_meta(r):
    a = r.obj.animation_data.action if r.obj.animation_data else None
    return json.loads(a["hm_metadata"]) if a and "hm_metadata" in a else {}


def sample_view(r):
    if not (r.obj.get("hm_sample") or r.obj.get("hm_bundled_actor")): return
    center = r.obj.matrix_world @ r.point("hips")
    world=r.obj.matrix_world.to_3x3()
    rotation = (world @ (-r.front+.38*r.left-.10*r.up)).to_track_quat("-Z","Y")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!="VIEW_3D": continue
            space=area.spaces.active
            space.region_3d.view_location=center
            space.region_3d.view_rotation=rotation
            space.region_3d.view_distance=(world@(r.up*r.height)).length*1.72
            space.region_3d.view_perspective="ORTHO"
            space.overlay.show_bones=False
            space.overlay.show_relationship_lines=False
            space.shading.color_type="TEXTURE" if r.obj.get("hm_bundled_actor") else "MATERIAL"


def isolate_face_action(keys, prepared):
    if keys in prepared: return
    prepared.add(keys)
    ad = keys.animation_data
    if ad and ad.action:
        source = ad.action
        slot = ad.action_slot.identifier if ad.action_slot else None
        source.use_fake_user = True
        ad.action = source.copy()
        ad.action.name = source.name+" · Motion"
        if slot: ad.action_slot = next(s for s in ad.action.slots if s.identifier==slot)


def blend_pose(previous, p, weight):
    for n in previous.q.keys() | p.q.keys():
        p.q[n] = previous.q.get(n,IDENTITY).slerp(p.q.get(n,IDENTITY),weight)
    for n in previous.loc.keys() | p.loc.keys():
        p.loc[n] = previous.loc.get(n,ZERO).lerp(p.loc.get(n,ZERO),weight)
    p.cache.clear()


def phrase_time(index, active, pause, location):
    """Return clip phase plus an explicit real-time hold. Pause samples do not consume motion."""
    if not pause:
        return index/(active-1),False
    stop = {"before":0,"mid":round((active-1)*.46),"hold":active-1}[location]
    holding = stop <= index < stop+pause
    k = stop if holding else index if index<stop else index-pause
    if location=="mid":
        # Ease to zero velocity on either side of the hesitation.
        if k<=stop:
            u=k/stop
            return .46*(u+u*u-u**3),holding
        u=(k-stop)/(active-1-stop)
        return .46+.54*(2*u*u-u**3),holding
    return k/(active-1),holding


def transition_frames(r,previous,item,prior,fps,active):
    if not previous: return 0
    if item["motion"]=="stand" and prior.get("motion")!="stand":
        # A recovery has its own duration, even if both endpoints are labelled 'stand'.
        reach=max((previous.point("hand."+s)-r.point("upper_arm."+s)).dot(r.front) for s in SIDES)
        seconds=(.72+min(.58,max(0,reach/r.height)*1.7))/item["speed"]
    elif item["motion"] in ("palm_up","point","reach"):
        seconds=.45/item["speed"]
    else: seconds=.22/item["speed"]
    return max(2,min(active-1,round(fps*seconds)))


def landing_goals(r, start, end, u):
    """Gather the trailing foot first, then release the forward leg.
    Only the swing foot leaves the support set. Reaching for the ground by
    stretching a nearly straight leg would also shift the horizontal anchor.
    """
    order=sorted(SIDES,key=lambda s:start.point("foot."+s).dot(r.front))
    goals={}
    for i,s in enumerate(order):
        role="foot."+s
        # The leading heel is in the air at the clip boundary. Let it touch
        # down and roll flat before lifting the trailing support foot.
        k=ease((u-.16)/.42-i)
        lift=16*k*k*(1-k)*(1-k)*r.height*.031
        step=start.point(role).copy()
        roll=ease(u/.16) if i else k
        if i:step+=r.up*(end.point(role)-step).dot(r.up)*roll
        goal=step.lerp(end.point(role),k)+r.up*lift
        heading=start.delta(role).slerp(end.delta(role),roll)
        goals[s]=(goal,heading,(k<=0 and (not i or roll>=1)) or k>=1)
    return goals


def keep_support_reachable(pose,goals):
    r=pose.rig
    drop=0.
    for s,(ankle,_,_) in goals.items():
        a,b,c=("thigh."+s,"shin."+s,"foot."+s)
        length=sum((r.point(j)-r.point(i)).length for i,j in ((a,b),(b,c)))-.001*r.height
        diff=pose.point(a)-ankle
        vertical=diff.dot(r.up)
        spare=max(0.,length**2-(diff-r.up*vertical).length_squared)**.5
        drop=max(drop,vertical-spare)
    if drop>0.:pose.offset_hips(pose.point("hips")-r.point("hips")-r.up*drop)
    for s,(point,heading,_) in goals.items():
        foot_lock(pose,s,point,heading)
        from controls import relax_ankle
        marker="toe."+s
        before=pose.point(marker).copy() if marker in r.names else None
        relax_ankle(pose,s)
        if before is not None and goals[s][2]:
            diff=before-pose.point(marker)
            if diff.length>1e-6:
                role="foot."+s
                foot_lock(pose,s,pose.point(role)+diff,pose.delta(role),preserve_bend=True)


def generate(r, sequence):
    from intent import STUDIES, GRASPS
    if any(item["motion"] in GRASPS for item in sequence):
        from grasp import generate as grasp
        if len(sequence)!=1:raise ValueError("手元の動作は単独で指定してください")
        return grasp(r,sequence[0])
    if any(item["motion"] in STUDIES for item in sequence):
        if len(sequence)!=1:raise ValueError("特殊な支持の演技は単独で生成してください")
        from study import generate_study
        return generate_study(r,sequence[0])
    ensure_writable(r)
    from contact import resting_lift,fit_supports
    r.sole_lift=resting_lift(r)
    transfer=None
    if (r.obj.get("hm_bundled_actor") and "Motion Chair" not in bpy.context.scene.objects
            and all(it["motion"] in ("sit","rise")
            and not it.get("object") and not it.get("target_world") and not it.get("overlay")
            and it.get("movement_reference","auto")=="auto" and it.get("contact","auto")=="auto"
            for it in sequence)):
        from seating import Transfer
        transfer=Transfer(r)
    mannequin_cups=set()
    default_holds=set()
    for item in sequence:
        bundled=r.obj.get("hm_bundled_actor") or r.obj.get("hm_sample")
        if item["motion"]=="hold" and bundled and not item.get("object") and not item.get("target_world"):
            fresh="Motion Cup" not in bpy.context.scene.objects
            item["object"] = default_cup(r,item["side"]).name
            if (fresh and r.obj.get("hm_bundled_actor") and r.obj.get("white_figure") and
                    not item.get("overlay") and not item.get("palm_world") and not item.get("direction_world")):
                default_holds.add(item["object"])
        if item["motion"]=="pick" and bundled and not item.get("object") and not item.get("target_world"):
            calibrated=bool(r.obj.get("hm_bundled_actor") and r.obj.get("white_figure")
                            and r.obj.get("hm_actor") in ("male","female") and not item.get("overlay")
                            and not item.get("direction_world") and not item.get("palm_world"))
            item["object"]=default_pickup(r,item["side"],calibrated).name
            if calibrated:mannequin_cups.add(item["object"])
        if item["motion"] in ("sit","rise") and bundled and not item.get("object") and not item.get("target_world"):
            clip=LIBRARY[item["motion"]]["clip"]
            seat=transfer.seat if transfer else retarget(r,clip,1 if item["motion"]=="sit" else 0).point("hips")-r.up*(.06*r.height)
            item["object"]=default_chair(r,seat).name
        mode = LIBRARY[item.get("overlay",item["motion"])].get("hand")
        if mode:
            sides = SIDES if LIBRARY[item.get("overlay",item["motion"])].get("bilateral") else [item["side"]]
            r.require([f"{d}{n}.{s}" for s in sides for d in DIGITS for n in (1,2,3)])
        if "object" in item and item["object"] not in bpy.context.scene.objects:
            raise ValueError("接触対象が見つかりません: "+item["object"])
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    timings=[phrasing.Timing(item,fps) for item in sequence]
    phrasing.sync_counted(sequence,timings)
    phrases=phrasing.plan(r,sequence,timings)
    single_support=(len(sequence)==1 and r.obj.get("hm_bundled_actor")
                    and r.obj.get("hm_actor")=="male" and sequence[0].get("contact","auto") in ("auto","both")
                    and sequence[0].get("movement_reference","auto")=="auto")
    # Only calibrate independent performances on the two fitted studio rigs.
    # Respect a caller's plant plan, reference clip, and all composite phrases.
    fitted_step=(len(sequence)==1 and r.obj.get("hm_bundled_actor") and r.obj.get("white_figure")
                 and sequence[0]["motion"] in ("turn","run")
                 and sequence[0].get("contact","auto")=="auto"
                 and sequence[0].get("movement_reference","auto")=="auto")
    fitted_turn=fitted_step and sequence[0]["motion"]=="turn"
    passage=None
    landing_index=None
    if len(sequence)>1 and r.obj.get("white_figure"):
        import passage as finite
        landing_index=finite.landing_index(sequence,timings,phrases)
        if landing_index is not None:
            from stride import soles
            profiles=soles(r)
            if not profiles or any(i.get("movement_reference","auto")!="auto" for i in sequence):
                landing_index=None
            else:
                r.sole_lift+=.00020*r.height
    if any(i.get("steps") for i in sequence) and landing_index is None:
        raise ValueError("二歩の指定には同梱の白い人形で自動接地の歩行と停止を指定してください")
    from digit_surface import idle_guard
    rest_digits=idle_guard(r,sequence)
    bridges=fk_bridges(r)
    prior=r.obj.animation_data
    old=prior.action if prior else None
    old_slot=prior.action_slot.identifier if prior and prior.action_slot else None
    a = make_action(r,"Motion · "+" + ".join(v["motion"] for v in sequence))
    if old:
        a["hm_original_action"]=old.name
        if old_slot:a["hm_original_slot"]=old_slot
    prev = {}
    meta = {"version":2,"sequence":sequence,"frames":{},"unknown":[]}
    if bridges:meta["fk_bridges"]=bridges
    if rest_digits:meta["rest_digits"]=sorted(rest_digits.values())
    current = 1
    end_pose = None
    travel = ZERO.copy()
    for event,item in enumerate(sequence):
        spec = LIBRARY[item["motion"]]
        # Explicit pauses replace the automatic resting portion of the gesture.
        timing,phrase=timings[event],phrases[event]
        hold,pause,active,nframes=timing.location,timing.pause,timing.active,timing.frames
        target_object = scene.objects.get(item.get("object",""))
        clip = spec.get("clip")
        jog=clip=="Jog_Fwd_Loop" and item.get("movement_reference","auto")=="auto" and item.get("contact","auto")=="auto"
        track={}
        if (jog and fitted_step and not pause and not item.get("overlay") and item.get("intensity",1)==1
                and all(role in r.names for role in ("hips","spine","chest","head","upper_arm.L","upper_arm.R"))):
            from stride import soles
            track=soles(r)
            if track:meta["rolling_support"]=True
        walk = None
        if (clip=="Walk_Loop" and (len(sequence)==1 or landing_index is not None) and not pause and not item.get("overlay")
                and item.get("movement_reference","auto")=="auto" and item.get("contact","auto")=="auto"
                and r.obj.get("white_figure")):
            from stride import Walk, soles
            if landing_index is None:profiles = soles(r)
            if profiles:
                distance = (retarget(r,clip,1).point("hips")-retarget(r,clip,0).point("hips")).dot(r.front)
                if item.get("steps")==2:distance*=.375
                walk = Walk(r,item,profiles,distance*item["intensity"],loop=landing_index is None)
                meta["rolling_support"] = True
                if walk.acting:meta["acting"]=walk.acting
                if landing_index is not None:
                    stop=(sequence[event+1],phrases[event+1])
                    initial=end_pose or finite.planted(r,*stop,0,timings[event+1])
                    settled=finite.planted(r,*stop,landing_index,timings[event+1])
                    passage=finite.Passage(walk,initial,settled,current,current+nframes+landing_index,blend_pose)
                    if timing.onset is not None:
                        passage.duration=min(timing.moving+.71,(passage.last-passage.first+timing.residual)/fps)*fps
                        passage.residual=timing.residual
                    meta["passage"]={"start":passage.first,"end":passage.last}
        if not walk and (item.get("scene") or item.get("personality") or (item["motion"]=="walk" and item.get("emotion")=="tense")):
            raise ValueError("指定の演技歩行には白い人形の単独歩行または対応する二歩の歩行と自動接地が必要です")
        plants,levels=contact_plan(r,clip) if not (walk or jog) and clip in ("Walk_Loop","Jog_Fwd_Loop","Sitting_Enter","Sitting_Exit") else (None,None)
        anchors = {}
        # An uninterrupted support foot keeps its world anchor across stationary
        # phrases, including a change from a parallel to an asymmetric stance.
        stationary={"stand","palm_up","palm_down","point","reach","hold","pinch","cross","weight",
                    "shrug","nod","tilt","spread","head_hold","explain","think","surprise","confused",
                    "laugh","angry","breathe","blink","gaze","fidget","adjust","open","fist","face_hand"}
        previous_frame=meta["frames"].get(str(current-1),{})
        transition=transition_frames(r,end_pose,item,previous_frame,fps,active)
        if phrase and phrase.returning:
            transition=min(active-1,max(transition,round(.80*active)))
        gathering=previous_frame.get("motion") in ("walk","run") and item["motion"] in stationary
        if gathering:transition=min(active-1,round(fps*1.05))
        if gathering and passage:transition=landing_index
        inherited_feet={}
        if end_pose and item["motion"] in stationary and previous_frame.get("motion") in stationary:
            for s in previous_frame["contacts"]:
                role="foot."+s
                inherited_feet[s]=(end_pose.point(role).copy(),end_pose.delta(role).copy())
        pickup_start = pickup_end = pickup_offset = None
        if item["motion"]=="pick" and target_object and target_object.type=="MESH":
            if target_object.parent or target_object.constraints or target_object.animation_data:
                raise ValueError("拾う対象には親・制約・既存アニメーションがない独立した物体を指定してください")
            pickup_start = target_object.matrix_world.translation.copy()
            side_sign = 1 if item["side"]=="L" else -1
            pickup_end = r.obj.matrix_world @ (r.point("hips")+r.vec(side_sign*.13,.19,.13)*r.height)
        for index in range(nframes):
            frame = current+index
            t,paused = phrase_time(index, active, pause, hold)
            motion_index,body_index=timing.indices(index)
            if timing.onset is not None:
                t,paused,seconds=timing.at_seconds(index)
                body_index=seconds*fps
            scene.frame_set(frame)
            world = r.obj.matrix_world
            target = target_object.matrix_world.translation.copy() if target_object else item.get("target_world")
            if pickup_start is not None:
                target = pickup_start.lerp(pickup_end,ease((t-.55)/.41))
            if target is not None: target = world.inverted() @ Vector(target)-travel
            params = dict(item,hold=0.) if hold else item
            if fitted_turn:params=dict(params,_fit_step=active-1)
            if single_support:params=dict(params,_upright_support=True)
            if item["motion"]=="hold" and item.get("object") in default_holds:params=dict(params,_cup_hold=True)
            if item.get("object") in mannequin_cups:params=dict(params,_mannequin_cup=True)
            if phrase:
                if index==0 and item["motion"]=="palm_up":
                    phrase.anticipate(r,params,synthesize,timing.moving if timing.onset is not None else (timing.body_frames-1)/fps)
                phrase.begin(params,t,body_index/fps)
                params=dict(params,_phrase=phrase)
            if target_object and target_object.type=="MESH":
                params = dict(params,_radius=min(target_object.dimensions.x,target_object.dimensions.y)*.49/max(.001,sum(world.to_scale())/3))
            approaching=passage is not None and frame<=passage.last
            if transfer:
                elapsed=(index-timing.stop)/fps if paused and not timing.still else 0.
                p,expected=transfer.pose(t,item,elapsed,pause/fps),{}
            elif approaching:
                p,supports=passage.pose(frame)
                expected={}
            elif walk:
                p,supports = walk.pose(t)
                expected = {}
            else:
                p,expected = synthesize(r,params,t,target)
            if clip=="Walk_Loop" and bundled and not walk:
                # Keep some toe roll in the shoe at late stance. An undivided
                # rigid boot pitching with the entire foot raises its ball too early.
                for side in SIDES:
                    foot,toe="foot."+side,"toe."+side
                    if toe in r.names:
                        axis=r.point(toe)-r.point(foot)
                        heading=p.delta(foot)
                        drop=max(0.,(axis-heading@axis).dot(r.up)/axis.length)
                        p.set_delta(foot,heading.slerp(IDENTITY,min(.32,drop*.64)))
            if jog:
                import running
                supports=running.stride(p,t,performance.amount(item),fitted_step,track)
            if index==0: origin=p.point("hips").copy()
            if index==nframes-1:
                stride=p.point("hips")-origin
                stride-=r.up*stride.dot(r.up)
                if approaching and walk:stride=r.front*walk.distance
            if levels and clip in ("Walk_Loop","Jog_Fwd_Loop"):
                at=t*(len(levels)-1)
                j=int(at)
                height=levels[j]+(levels[min(len(levels)-1,j+1)]-levels[j])*(at-j)
                support=plants[round(at)] if item.get("contact","auto")=="auto" else ()
                if support:
                    # Use the actual resampled foot heights at touchdown. Interpolating
                    # authoring frames alone can extend a knee in the first planted frame.
                    markers=[("toe."+s if "toe."+s in r.names else "foot."+s) for s in support]
                    offsets=[(r.point(role)-p.point(role)).dot(r.up) for role in markers]
                    # Split the height discrepancy in double support while keeping
                    # spare extension in the leg with the higher unpinned foot.
                    height=.5*(min(offsets)+sum(offsets)/len(offsets))
                    if bundled and clip=="Walk_Loop" and len(offsets)>1:
                        height+=.14*(max(offsets)-min(offsets))
                p.offset_hips(p.point("hips")-r.point("hips")+r.up*height)
            if not transfer and item["motion"] in ("sit","rise") and target is not None:
                end = 1 if item["motion"]=="sit" else 0
                landmark = retarget(r,clip,end).point("hips")
                offset = target+r.up*(r.height*.06)-landmark
                p.offset_hips(p.point("hips")-r.point("hips")+offset*ease(t if end else 1-t))
            if travel.length_squared and not approaching:
                p.offset_hips(p.point("hips")-r.point("hips")+travel)
            mix = 1.
            landing={}
            step=motion_index+1 if phrase else motion_index
            if timing.onset is not None and phrase and phrase.returning:
                step=body_index
                transition=.80*timing.moving*fps
            if phrase and item["motion"]=="palm_up" and previous_frame.get("motion")=="stand" and previous_frame.get("offer_clock") is not None:
                # These adjoining poses already share a running stance clock.
                step=transition
            if end_pose and step<transition and not approaching and not transfer:
                u=step/transition
                if gathering:landing=landing_goals(r,end_pose,p,u)
                mix=performance.offer_progress(u,0,0) if item["motion"]=="stand" else ease(u)
                if phrase and phrase.returning:
                    phrase.recovery(end_pose,p,u,blend_pose)
                else:
                    blend_pose(end_pose,p,mix)
                if landing:keep_support_reachable(p,landing)
            if pickup_start is not None:
                # Keep the object's orientation while the hand lifts it off its support.
                side=item["side"]
                role="hand."+side
                _,normal,_=r.palm_axes(side)
                offset=cup_pad(r,side,True)+normal*params["_radius"]
                pad_center=world @ (p.point(role)+p.delta(role) @ offset)
                if .48<=t<=.55 and pickup_offset is None:
                    delta=pickup_start-pad_center
                    if delta.length<=.009*r.height*sum(world.to_scale())/3: pickup_offset=delta
                if t<.55 or pickup_offset is None:
                    target_object.location=pickup_start
                else:
                    target_object.location=pad_center+pickup_offset
                if t<.48: expected.get(side,{}).pop("grasp_object",None)
                if index==nframes-1 and pickup_offset is None:
                    meta["unknown"].append("拾う対象に届かず、物体を元の位置に保持しました")
                target_object.keyframe_insert(data_path="location",frame=frame)
            contacts = transfer.contacts if transfer else []
            for s in (() if transfer else SIDES):
                toe = ("toe."+s) if ("toe."+s) in r.names else "foot."+s
                contact = item.get("contact","auto")
                planted = (contact=="both" or (contact=="left" and s=="L") or (contact=="right" and s=="R"))
                if contact=="auto":
                    planted = s in plants[round(t*(len(plants)-1))] if plants else True
                    if jog or walk or approaching:planted=s in supports
                    if fitted_turn:
                        from controls import turn_step
                        planted=turn_step(t,s==item["side"],active-1) in (0.,1.)
                    elif item["motion"]=="turn":
                        planted=(p.point("foot."+s)-r.point("foot."+s)).dot(r.up)<.008*r.height
                    if landing:planted=landing[s][2]
                if planted:
                    contacts.append(s)
                    if s in inherited_feet:
                        foot_lock(p,s,*inherited_feet[s],preserve_bend=True)
                    if not (jog or walk) and clip in ("Walk_Loop","Jog_Fwd_Loop","Sitting_Enter","Sitting_Exit"):
                        marker = p.point(toe).copy()
                        if s not in anchors:
                            anchors[s] = marker-r.up*(marker-r.point(toe)).dot(r.up)
                        d = anchors[s]-marker
                        foot_lock(p,s,p.point("foot."+s)+d,p.delta("foot."+s),preserve_bend=True)
                else:
                    anchors.pop(s,None)
                if approaching:continue
                if phrase or item["motion"] in ("stand","explain","sit","rise","turn"):
                    fit_generated_stance(p,s,turn=item["motion"]=="turn",style=item["style"],
                                         knee_out=.21 if fitted_turn and r.obj.get("hm_actor")=="female" else 0.)
                if not walk:
                    project_leg(p, s, item["style"], planted)
            residual=phrase.keep_hand(p) if phrase else None
            meta["frames"][str(frame)] = {"targets":expected,"contacts":contacts,"event":event,
                "phase":t,"pause":hold if paused else None,"blend":mix,
                "body_seconds":body_index/fps,"pause_mode":item.get("pause_mode") if paused else None,
                "offer_clock":phrase.clock if phrase else None,
                "wrist_error_rig":residual if phrase and phrase.anchor else None,
                "dynamic":approaching or bool(landing) or item["motion"] in ("walk","run","sit","rise","pick","turn") or (item["motion"]=="squat" and t<.80),"motion":item["motion"],"style":item["style"]}
            fold={s:goal.pop("_knuckle")*mix for s,goal in expected.items() if "_knuckle" in goal}
            if track:meta["frames"][str(frame)]["sole_roll"]=True
            if walk and walk.loop:meta["frames"][str(frame)]["walk_roll"]=True
            if fitted_step and jog and r.obj.get("hm_actor")=="female":meta["frames"][str(frame)]["studio_stride"]=True
            if fold:meta["frames"][str(frame)]["knuckle"]=fold
            if params.get("_cup_hold"):meta["frames"][str(frame)]["calibrated_hold"]=True
            if params.get("_mannequin_cup"):meta["frames"][str(frame)]["calibrated_pickup"]=True
            if transfer and transfer.body.bundled and (
                (item["motion"]=="sit" and t>=1.-1e-8) or
                (item["motion"]=="rise" and t<=1e-8)
            ):
                meta["frames"][str(frame)]["lap_support"]={s:{"leg":s,"mm":5.} for s in SIDES}
            for name in rest_digits:
                p.q[name]=IDENTITY
            for name in set(r.names.values()) | p.q.keys() | set(bridges):
                write_rotation(r.obj.pose.bones[name],p.q.get(name,IDENTITY),frame,prev)
            hip = r.obj.pose.bones[r.names["hips"]]
            hip.location = p.loc.get(hip.name,ZERO)
            hip.keyframe_insert(data_path="location",frame=frame,group=hip.name)
            # Both the pelvis and first spine can be parents of the legs.
            # Key their channels at the same instants as the IK solution.
            if track and index+1<nframes:
                divisions=4 if fps<48 else 2
                for sample in range(1,divisions):
                    at=frame+sample/divisions
                    phase=(index+sample/divisions)/(nframes-1)
                    mid,_=synthesize(r,params,phase,target)
                    locked=running.stride(mid,phase,performance.amount(item),True,track)
                    for side in SIDES:
                        project_leg(mid,side,item["style"],side in locked)
                    for role in ("hips","spine","thigh.L","thigh.R","shin.L","shin.R","foot.L","foot.R"):
                        name=r.names[role]
                        write_rotation(r.obj.pose.bones[name],mid.q.get(name,IDENTITY),at,prev)
                    hip.location=mid.loc[hip.name]
                    hip.keyframe_insert(data_path="location",frame=at,group=hip.name)
            if (walk and index+1<nframes) or (approaching and frame<passage.last):
                # Sample the very same IK path between display frames, not the
                # linear interpolation of two different knee solutions.
                mid,_ = passage.pose(frame+.5) if approaching else walk.pose((index+.5)/(nframes-1))
                for name in set(r.names.values()) | mid.q.keys():
                    write_rotation(r.obj.pose.bones[name],mid.q.get(name,IDENTITY),frame+.5,prev)
                hip.location = mid.loc[hip.name]
                hip.keyframe_insert(data_path="location",frame=frame+.5,group=hip.name)
        end_pose = p
        if item["motion"] in ("walk","run"):
            travel+=stride
        current += nframes
    scene.frame_start,scene.frame_end = 1,current-1
    from facial import write_face
    write_face(r,meta)
    if r.obj.get("hm_fit_skin"):
        from drape import fit
        fitted=fit(r,meta)
        if fitted:meta["arm_clearance"]=fitted
    linearize(a)
    if walk or passage or track:
        from stride import periodic_curves
        periodic_curves(curves(a),periodic=passage is None)
        meta["support_fit"]={"method":"rigid_sole_roll"}
    else:
        if transfer or fitted_step:
            # Sample the same continuous arc for body and limbs when fitting
            # contacts. Linear subframes can otherwise trigger spurious fixes.
            from stride import periodic_curves
            periodic_curves(curves(a),periodic=bool(fitted_step and not fitted_turn))
        else:
            ease_fast_channels(r,a,meta)
        meta["support_fit"]=fit_supports(r,scene,meta)
        if transfer or fitted_step:
            # A floor correction can insert keys and change the slopes.
            # Match the incoming/outgoing velocity on the jogging cycle.
            periodic_curves(curves(a),periodic=bool(fitted_step and not fitted_turn))
    # Keep the cubic tangents on unmodified segments. Avoid overshoot near fitted keys.
    for curve in curves(a):
        for key in curve.keyframe_points:
            if key.interpolation=="BEZIER" and key.handle_right_type!="FREE":key.interpolation="LINEAR"
    from surface import correct_reference_surface
    surface=correct_reference_surface(r,a,frames=meta["frames"])
    if surface: meta["reference_surface"]=surface
    if any(t.get("studio_stride") for t in meta["frames"].values()):a["hm_studio_stride"]=True
    lap={k:v["lap_support"] for k,v in meta["frames"].items() if v.get("lap_support")}
    from offer_check import declared
    waits=declared(meta,set())
    if track or (walk and walk.loop):
        a["hm_run_spec" if track else "hm_walk_spec"]=json.dumps({k:v["contacts"] for k,v in meta["frames"].items()},separators=(",",":"))
    if fitted_turn:
        a["hm_turn_spec"]=json.dumps({k:v["contacts"] for k,v in meta["frames"].items()},separators=(",",":"))
    if waits:a["hm_offer_spec"]=json.dumps(waits,separators=(",",":"))
    from contact import hand_frames
    for kind in ("pinch","fist"):
        contacts=hand_frames(meta["frames"],kind)
        if contacts:a["hm_"+kind+"_spec"]=json.dumps(contacts,separators=(",",":"))
    if mannequin_cups or default_holds:
        from contact import cup_frames
        holds=cup_frames(meta["frames"])
        if not holds:meta["unknown"].append("カップの5指の保持区間がありません")
        a["hm_cup_spec"]=json.dumps(holds,separators=(",",":"))
    if lap:
        a["hm_lap_spec"]=json.dumps(lap,separators=(",",":"))
    a["hm_metadata"] = json.dumps(meta,ensure_ascii=False,separators=(",",":"))
    scene.frame_set(1)
    sample_view(r)
    return a


def evaluated_pose(r, ob):
    p = Pose(r)
    # Recover bone-local channels from evaluated matrices, including parent constraints.
    for pb in ob.pose.bones:
        b = pb.bone
        parent = pb.parent
        kwargs = {"parent_matrix":parent.matrix,"parent_matrix_local":parent.bone.matrix_local} if parent else {}
        m = b.convert_local_to_pose(pb.matrix,b.matrix_local,invert=True,**kwargs)
        loc,q,scale = m.decompose()
        p.q[pb.name] = q
        p.loc[pb.name] = loc
        # Native evaluated coordinates include constraint stretch, object scale and inheritance.
        p.cache[pb.name] = (pb.head.copy(),pb.matrix.to_quaternion())
    return p
