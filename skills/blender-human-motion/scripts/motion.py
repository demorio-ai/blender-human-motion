"""Blender background entry point. All public operations run offline."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parent))
from animation import action_meta, generate, open_scene
from audit import inspect
from intent import GRASPS, STUDIES, LIBRARY, PERFORMANCES, bundled_actor, from_text, normalize, number
from repair import repair
import recipes as book


def read_json(path):
    if not path: return None
    p = Path(path)
    if p.stat().st_size>16_000_000: raise ValueError("JSONが大きすぎます")
    def distinct(pairs):
        values = {}
        for key, value in pairs:
            if key in values: raise ValueError(f"JSONで同じキーが重複しています: {key}")
            values[key] = value
        return values
    return json.loads(p.read_text("utf-8-sig"),object_pairs_hook=distinct,
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError("Non-finite number")))


def validate_constraints(raw):
    if raw is None: return None
    if not isinstance(raw,dict) or set(raw)-{"body_fit","body_type","held_items","grip_slots","com_landmarks","require_character_limits","character_limits","floor_z","floor_velocity_m_s","objects","frames","loop","protect","seat","half_frames","sample_hz","require_leg_reference","check_digit_surfaces","check_sole_patches","offer_holds","hand_transits","hand_openings","box_pairs","box_lifts","box_rests","arm_returns","hand_clearances","box_grasps","object_grips"}: raise ValueError("拘束JSONのキーを確認してください")
    if "body_fit" in raw and type(raw["body_fit"]) is not bool:
        raise ValueError("body_fit は真偽値です")
    import character
    character.validate(raw)
    if "object_grips" in raw:
        import object_grip
        object_grip.validate(raw["object_grips"])
    if "box_grasps" in raw:
        import grip_surface
        grip_surface.validate(raw["box_grasps"])
    if "hand_clearances" in raw:
        import hand_clearance
        hand_clearance.validate(raw["hand_clearances"])
    if "arm_returns" in raw:
        import arm_return
        arm_return.validate(raw["arm_returns"])
    if "box_rests" in raw:
        from box_rest import validate as validate_rests
        validate_rests(raw["box_rests"])
    if "box_lifts" in raw:
        from lift_motion import validate as validate_lifts
        validate_lifts(raw["box_lifts"])
    if "box_pairs" in raw:
        from solid_contact import validate as validate_box_pairs
        validate_box_pairs(raw["box_pairs"])
    if "hand_openings" in raw:
        from finger_opening import validate as validate_openings
        validate_openings(raw["hand_openings"])
    if "hand_transits" in raw:
        from offer_check import validate_transits
        validate_transits(raw["hand_transits"])
    if "offer_holds" in raw:
        from offer_check import validate
        validate(raw["offer_holds"])
    if "floor_velocity_m_s" in raw:
        v=raw["floor_velocity_m_s"]
        if not isinstance(v,list) or len(v)!=2:raise ValueError("floor_velocity_m_s はワールドXYの2成分です")
        for x in v:number(x,-100000,100000,"floor_velocity_m_s")
        if any(v) and raw.get("check_sole_patches"):raise ValueError("移動床と固定床の足裏追跡は併用できません")
    if "check_sole_patches" in raw and not isinstance(raw["check_sole_patches"],bool):
        raise ValueError("check_sole_patches は真偽値です")
    if "check_digit_surfaces" in raw and not isinstance(raw["check_digit_surfaces"],bool):
        raise ValueError("check_digit_surfaces は真偽値です")
    if "require_leg_reference" in raw and not isinstance(raw["require_leg_reference"],bool):
        raise ValueError("require_leg_reference は真偽値です")
    if "sample_hz" in raw:number(raw["sample_hz"],1,240,"sample_hz")
    if "half_frames" in raw and not isinstance(raw["half_frames"],bool):raise ValueError("half_frames は真偽値です")
    if "seat" in raw and (not isinstance(raw["seat"],str) or not raw["seat"].strip()):
        raise ValueError("seat には座面のオブジェクト名を指定してください")
    protected=raw.get("protect",[])
    if not isinstance(protected,list) or not all(isinstance(k,str) and k for k in protected):
        raise ValueError("protect は動きを保護する部位名の配列です")
    if "loop" in raw and not isinstance(raw["loop"],bool): raise ValueError("loop は真偽値です")
    if "floor_z" in raw: number(raw["floor_z"],-100000,100000,"floor_z")
    obj = raw.get("objects",[])
    if not isinstance(obj,list) or len(obj)>50 or not all(isinstance(v,str) and v for v in obj): raise ValueError("objects は対象名の配列です")
    frames = raw.get("frames",{})
    if not isinstance(frames,dict): raise ValueError("frames はフレーム番号をキーにします")
    for f,v in frames.items():
        if not str(f).lstrip("-").isdigit() or not isinstance(v,dict) or set(v)-{"contacts","targets","dynamic","motion","elbow_guides","hand_support","lap_support","trajectory","planes"}: raise ValueError("フレーム拘束が不正です")
        for kind in ("trajectory","planes"):
            group=v.get(kind,{})
            if not isinstance(group,dict) or len(group)>96:raise ValueError("対象ごとに計測点を指定してください")
            for key,spec in group.items():
                fields={"world","mm"}
                if kind=="planes":fields.update(("normal","role","center","object","lock"))
                extra={"pad"} if kind=="planes" else set()
                book.object_keys(spec,fields|extra,fields)
                if "pad" in spec:book.require(spec["pad"] in ("palm","digits","thumb") and str(spec["role"]).startswith("hand."),"接触部位の指定が不正です")
                book.vector(spec["world"],limit=100000)
                book.number(spec["mm"],.5,50)
                role=key if kind=="trajectory" else spec["role"]
                book.require(role in book.ROLES,"軌道の部位を確認してください")
                if kind=="planes":
                    book.vector(spec["center"],limit=100000)
                    book.require(sum(u*u for u in book.vector(spec["normal"]))>1e-8,"接触面の向きがゼロ")
                    book.require(type(spec["lock"]) is bool,"接触の固定を真偽値で指定")
                    if spec["object"] is not None:book.string(spec["object"],128)
        if "lap_support" in v:
            lap=v["lap_support"]
            if not isinstance(lap,dict) or not lap or set(lap)-{"L","R"}:
                raise ValueError("lap_support は手の左右を指定してください")
            for cue in lap.values():
                if not isinstance(cue,dict) or set(cue)!={"leg","mm"} or cue["leg"] not in ("L","R"):
                    raise ValueError("腿の側 leg と許容距離 mm を指定してください")
                number(cue["mm"],.5,50,"lap_support.mm")
        support=v.get("hand_support",{})
        if not isinstance(support,dict) or set(support)-{"L","R"}:
            raise ValueError("hand_support は左右別の水平面のワールドZ座標です")
        for height in support.values():number(height,-100000,100000,"hand_support")
        guides = v.get("elbow_guides", {})
        if not isinstance(guides, dict) or set(guides)-{"L","R"}:
            raise ValueError("elbow_guidesはL・R別に指定してください")
        for guide in guides.values():
            if not isinstance(guide, dict) or set(guide)-{"world","tolerance_deg"} or "world" not in guide:
                raise ValueError("肘ガイドにはworldのXYZ座標を指定してください")
            point = guide["world"]
            if not isinstance(point, list) or len(point)!=3:
                raise ValueError("worldにはXYZの3要素を指定してください")
            for n in point: number(n,-100000,100000,"world")
            number(guide.get("tolerance_deg",6),0,180,"tolerance_deg")
        if "contacts" in v and (not isinstance(v["contacts"],list) or any(a not in ("L","R") for a in v["contacts"])): raise ValueError("contactsは左右の配列です")
        if "dynamic" in v and not isinstance(v["dynamic"],bool): raise ValueError("dynamic は真偽値です")
        if not isinstance(v.get("targets",{}),dict): raise ValueError("targets は部位ごとのオブジェクトです")
        for side,goals in v.get("targets",{}).items():
            if side not in ("L","R") or not isinstance(goals,dict) or set(goals)-{"palm","finger","bearing","pinch","fist"}: raise ValueError("targets の部位を確認してください")
            for kind,vec in goals.items():
                if kind in ("pinch","fist"):
                    if vec is not True or ("pinch" in goals and "fist" in goals):
                        raise ValueError("接触中のコマだけ pinch または fist の片方を true にしてください")
                    continue
                if not isinstance(vec,list) or len(vec)!=3: raise ValueError("方向はXYZの配列です")
                for n in vec: number(n,-100000,100000,"direction")
                if sum(n*n for n in vec)<1e-12: raise ValueError("方向はゼロにできません")
    return raw


def new_path(path, suffix):
    if not path: return None
    p = Path(os.path.abspath(path)).resolve()
    if p.suffix.lower()!=suffix: raise ValueError("出力拡張子は "+suffix)
    if p.exists(): raise FileExistsError("出力名が使用済みです: "+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def publish(path, writer):
    if path is None: return
    with tempfile.TemporaryDirectory(dir=path.parent,prefix=".motion-") as temp:
        # Relative paths in an existing scene must resolve from its final directory.
        tmp = Path(temp)/path.name
        if path.suffix==".blend":
            import uuid
            tmp = path.parent/(".motion-"+uuid.uuid4().hex+".blend")
        try:
            result=writer(tmp)
            if isinstance(result,set) and result!={"FINISHED"}:
                raise RuntimeError("保存に失敗したため出力を取り消しました")
            # Hard link is an atomic no-clobber publish. Fall back to exclusive streaming on FAT.
            try: os.link(tmp,path)
            except FileExistsError: raise
            except OSError:
                import shutil
                with path.open("xb") as dest:
                    try:
                        with tmp.open("rb") as src: shutil.copyfileobj(src,dest)
                    except BaseException:
                        dest.close()
                        path.unlink(missing_ok=True)
                        raise
        finally:
            tmp.unlink(missing_ok=True)


def main(argv):
    ap = argparse.ArgumentParser(description="Blender 人体動作生成・検証")
    ap.add_argument("command",choices=("library","gallery","map","prepare","calibrate-legs","generate","inspect","correct","restore","capture","replay","capture-elbow",
        "catalog","capabilities","import-motion","adopt","export-motion","record-motion","check-motion"))
    ap.add_argument("--id"); ap.add_argument("--library-dir"); ap.add_argument("--name")
    ap.add_argument("--replace",action="store_true")
    ap.add_argument("--preview",action="store_true",help="下書きの高速プレビュー。全編検査と補正は保留")
    ap.add_argument("--input"); ap.add_argument("--armature"); ap.add_argument("--action")
    ap.add_argument("--mapping"); ap.add_argument("--output"); ap.add_argument("--report")
    ap.add_argument("--auto-rig",action="store_true",help="未リグの単一全身メッシュにFK骨格とウェイトを作成して校正")
    ap.add_argument("--mesh",help="未リグの全身オブジェクト名")
    ap.add_argument("--auto-calibrate",action="store_true",help="初期姿勢の変形、接触を調べて動作に反映")
    ap.add_argument("--leg-profile", help="左右の股・膝の中立校正JSON")
    ap.add_argument("--leg-rest-axes",action="store_true",help="外部FKの骨軸で脚を比較します。中立未測定、全身検査専用")
    ap.add_argument("--neutral-frames", help="校正に使うActionのフレーム番号と静止時の角度を含むJSON")
    ap.add_argument("--review",help="inspect / correct の単体で開ける検査結果 .html")
    ap.add_argument("--only-wrist",choices=("L","R"),help="全Actionで指定した側の手首の曲げ戻しだけを補正")
    ap.add_argument("--constraints"); ap.add_argument("--text"); ap.add_argument("--request")
    ap.add_argument("--hand-only",choices=("L","R"),help="inspect で片手だけのリグの指を検査")
    ap.add_argument("--body-type",choices=("auto","realistic","anime","stylized"))
    ap.add_argument("--require-character-limits",action="store_true")
    ap.add_argument("--fit-body",action="store_true",help="外部の人物の体格を計測して生成・検査・接地補正")
    ap.add_argument("--fit-skin",help="別ファイルに表面補正を追加するFKメッシュ名")
    ap.add_argument("--only-elbow-guides",action="store_true",help="肘ガイドだけを補正して手首を保護する")
    ap.add_argument("--elbow-reference",help="体格とフレーム数に合わせて使う肘軌道の参照JSON")
    ap.add_argument("--side",choices=("L","R","both"),default="R")
    ap.add_argument("--tolerance-deg",type=float,default=6)
    ap.add_argument("--performance",choices=PERFORMANCES,help="Override the acting quality of each generated segment")
    ap.add_argument("--actor",choices=("female","male","white-female","white-male"),help="同梱の着衣モデルまたは白い人形を選ぶ")
    ap.add_argument("--fps",type=int,choices=(24,30,60),help="同梱モデルを指定したフレームレートで生成")
    ap.add_argument("--performance-amount",type=float,help="Blend the acting quality from 0 (original) to 1 (full)")
    ap.add_argument("--style",type=float,default=1); ap.add_argument("--start",type=int); ap.add_argument("--end",type=int)
    ap.add_argument("--bake-controls",action="store_true"); ap.add_argument("--no-mesh",action="store_true")
    ap.add_argument("--clip"); ap.add_argument("--require-clear",action="store_true")
    args = ap.parse_args(argv)
    cmd = args.command
    if args.mesh and not args.auto_rig:ap.error("--mesh は --auto-rig と一緒に指定してください")
    if args.auto_rig and (args.mapping or args.armature):ap.error("自動リグと既存骨の指定は併用できません")
    if args.auto_rig or args.auto_calibrate or cmd=="prepare":
        if cmd not in ("generate","prepare") or not args.input or not args.output or args.action or args.preview:
            ap.error("準備・自動校正は prepare または generate の --input と新しい --output を指定。プレビュー不可")
        args.fit_body=args.auto_calibrate=True
    if args.only_wrist and (cmd!="correct" or args.no_mesh or args.only_elbow_guides or args.bake_controls
                            or args.fit_skin or args.start is not None or args.end is not None):
        ap.error("--only-wrist は既存FKの全区間・メッシュ付きの単独補正専用です")
    if args.review and cmd not in ("inspect","correct"):
        ap.error("--review は inspect と correct で指定できます")
    review_path = new_path(args.review,".html")
    if review_path:
        from triage import Review
        review = Review()
    if args.fps and (cmd!="generate" or args.input):
        ap.error("--fps は同梱モデルの新規生成で指定してください")
    if args.leg_rest_axes and (cmd!="inspect" or args.hand_only or args.leg_profile):
        ap.error("--leg-rest-axes は脚の校正JSONを使わない全身 inspect 専用です")
    if args.hand_only and (cmd!="inspect" or not args.input):ap.error("--hand-only は既存ファイルの inspect 専用です")
    if args.actor and (cmd not in ("generate","gallery") or args.input):
        ap.error("--actor は同梱モデルのgenerateまたはgalleryで指定します")
    if cmd!="generate" and (args.performance is not None or args.performance_amount is not None):
        ap.error("演技の指定はgenerateで使います")
    if args.only_elbow_guides and cmd!="correct": ap.error("--only-elbow-guidesはcorrectのオプションです")
    if args.elbow_reference and cmd not in ("correct","inspect"): ap.error("--elbow-referenceはinspect・correctに使います")
    if cmd=="capture-elbow" and not (args.input and args.report): ap.error("capture-elbowには--input・--reportが必要です")
    root=args.library_dir
    if cmd in ("catalog","capabilities","import-motion","adopt","export-motion","check-motion"):
        report=new_path(args.report,".json")
        if cmd=="catalog":result={"items":book.inventory(root)}
        elif cmd=="capabilities":result=book.capabilities()
        elif cmd=="adopt":result=book.adopt(root,args.id,args.replace)
        elif cmd=="export-motion":
            if not args.output:ap.error("--output に新しい .hmotion.json を指定")
            doc=book.get(root,args.id)
            dest=new_path(args.output,".json")
            if dest==report:ap.error("レポートと出力を分けてください")
            publish(dest,lambda tmp:tmp.write_bytes(book.encoded(doc)))
            result={"id":args.id,"name":doc["name"],"path":str(dest)}
        else:
            if not args.request:ap.error("--request に動作ファイルを指定")
            doc=book.check_recording(book.read(args.request))
            token=book.add(doc,root,shared=True) if cmd=="import-motion" else book.signature(doc)
            result={"id":token,"name":doc["name"],"format":book.FORMAT,"imported":cmd=="import-motion"}
        if report:publish(report,lambda tmp:tmp.write_bytes(book.encoded(result)))
        else:print(json.dumps(result,ensure_ascii=False))
        return
    if cmd=="library":
        print(json.dumps({k:v["words"] for k,v in LIBRARY.items()},ensure_ascii=False,indent=2)); return
    if cmd in ("inspect","correct","restore","capture","record-motion") and not args.input: ap.error("--input が必要です")
    if cmd=="calibrate-legs" and not (args.input and args.neutral_frames and args.report):
        ap.error("calibrate-legs には --input・--neutral-frames・--report が必要です")
    if cmd in ("gallery","generate","correct","restore","capture","replay") and not args.output: ap.error("--output が必要です")
    if cmd=="replay" and not args.clip: ap.error("--clip に録画データを指定してください")
    if cmd=="generate" and sum(bool(k) for k in (args.text,args.request,args.id))!=1:
        ap.error("--text / --request / --id を1つ指定してください")
    if cmd=="record-motion" and args.output:ap.error("record-motion の保存先は --library-dir です")
    if cmd=="record-motion" and not args.name:ap.error("--name で録画名を指定してください")
    out = new_path(args.output,".gz" if cmd=="capture" else ".blend")
    rep = new_path(args.report,".json")
    if cmd=="gallery":
        if args.input or args.request: ap.error("gallery は --actor で同梱モデルを選びます")
        from gallery import build_gallery
        result = {}
        publish(out,lambda tmp:result.update(build_gallery(bundled_actor(args.text,args.actor),tmp)))
        if rep: publish(rep,lambda tmp:tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8"))
        print(json.dumps(result,ensure_ascii=False))
        return
    raw_map = read_json(args.mapping)
    if raw_map is not None and (not isinstance(raw_map,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in raw_map.items())):
        raise ValueError("mappingには人体部位からボーン名への対応表を指定してください")
    style = number(args.style,.5,1.5,"style")
    constraints = validate_constraints(read_json(args.constraints))
    if (args.require_character_limits or args.body_type) and not (args.fit_body or cmd=="map"):
        ap.error("体格の指定には --fit-body または map を使ってください")
    if args.input and (args.fit_body or cmd=="map"):
        import character
        constraints=character.external(args.input,constraints or {},read_json)
        if args.body_type:constraints["body_type"]=args.body_type
        if args.require_character_limits:constraints["require_character_limits"]=True
    if args.fit_body:
        if (not args.input or cmd not in ("prepare","generate","inspect","correct") or args.only_wrist or
                args.hand_only or args.bake_controls or args.fit_skin or args.only_elbow_guides or
                args.no_mesh or args.elbow_reference or cmd!="inspect" and (args.start is not None or args.end is not None)):
            ap.error("--fit-body は既存の人物の単独の生成・全身検査・全区間の接地補正用です")
        if cmd in ("inspect","correct"):constraints={**(constraints or {}),"body_fit":True}
        elif args.actor:ap.error("外部の体格別生成に同梱モデルの指定は不要です")
    model=bundled_actor(args.text,args.actor) if cmd=="generate" and not args.input else "male"
    doc=None
    heads=None
    if cmd=="generate":
        from acting import ratio_and_text
        if args.text:heads,args.text=ratio_and_text(args.text)
        raw=read_json(args.request)
        if args.id:doc=book.get(root,args.id)
        elif isinstance(raw,dict) and "format" in raw:
            doc=book.check_recording(book.read(args.request))
            book.add(doc,root)
        elif args.text:
            found=book.resolve(args.text,root)
            if found and found["name"] not in STUDIES:doc=found
        if doc:
            seq=normalize({"sequence":doc["sequence"]},args.performance,args.performance_amount) if "sequence" in doc else [{"motion":doc["name"]}]
        else:seq=normalize(raw if args.request else from_text(args.text),args.performance,args.performance_amount)
        if seq[0]['motion'] in GRASPS:
            if heads:raise ValueError('手元の生成は同梱の白い人形の標準体格に対応しています')
            if args.input or (args.actor and not model.startswith('white-')):
                raise ValueError('手元の生成は同梱の白い人形で試してください。既存リグには inspect が使えます')
            if not model.startswith('white-'):model='white-'+model
            if not args.fps:args.fps=30
        if (doc or seq[0]["motion"] in STUDIES) and not args.input:
            if not args.actor and not model.startswith("white-"):model="white-"+model
            if not args.fps:args.fps=60
        heads=heads or seq[0].get("heads")
        if heads and args.input:raise ValueError("既存のリグの頭身は変更できません")
        directed=any(i.get("scene") or i.get("personality") or (i.get("motion")=="walk" and i.get("emotion")=="tense") for i in seq)
        if (directed or heads) and not args.input and not model.startswith("white-"):
            if args.actor:raise ValueError("演技歩行・頭身指定は white-male / white-female に対応しています")
            model="white-"+model
    if args.auto_rig:
        from auto_rig import build
        path=Path(os.path.abspath(args.input)).resolve()
        if not path.is_file() or path.suffix.lower()!=".blend":ap.error("自動リグの入力は .blend です")
        if bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)!={"FINISHED"}:
            raise RuntimeError("自動リグの入力を開けませんでした")
        from action_guard import require_compatible_file
        require_compatible_file()
        r=build(args.mesh)
    else:
        r = open_scene(args.input,args.armature,raw_map,model)
    calibration=None
    if args.auto_calibrate or (args.fit_body and cmd=="generate" and r.obj.get("hm_calibration_v1")):
        from body_scan import prepare
        constraints,calibration=prepare(r,constraints or {},fresh=args.auto_rig)
    if heads is not None:
        from acting import proportion
        r=proportion(r,heads)
    if args.fps:
        bpy.context.scene.render.fps=args.fps
        bpy.context.scene.render.fps_base=1.
    scene = bpy.context.scene
    ad = r.obj.animation_data
    if args.action:
        if not ad or args.action not in bpy.data.actions: raise ValueError("指定Actionがありません")
        if sum(a.name==args.action for a in bpy.data.actions)!=1:
            raise ValueError("同名のActionがあります。選択対象を確認してください")
        ad.action = bpy.data.actions[args.action]
        from surface import activate_surface
        activate_surface(r,ad.action)
    if args.bake_controls and cmd in ("generate","correct","replay"):
        from bake import fk_copy
        r = fk_copy(r)
        ad = r.obj.animation_data
    import take_state
    source=take_state.capture(r) if args.input and cmd in ("generate","correct","replay") else None
    if args.leg_profile:
        from legs import for_rig,validate_profile
        r.leg_profile = for_rig(validate_profile(read_json(args.leg_profile)),r)
        r.obj["hm_leg_profile"] = json.dumps(r.leg_profile, ensure_ascii=False)
    if args.fit_skin is not None:
        if not args.input or cmd not in ("generate","correct","replay") or args.no_mesh:
            ap.error("--fit-skin は既存人物への生成・補正・再生にメッシュ検査ありで指定してください")
        from surface import select_skin
        select_skin(r,args.fit_skin)
    first = args.start if args.start is not None else scene.frame_start
    last = args.end if args.end is not None else scene.frame_end
    if last<first: raise ValueError("フレーム範囲が逆です")
    if args.start is not None or args.end is not None:
        scene.frame_start,scene.frame_end = first,last
        if (scene.frame_start,scene.frame_end)!=(first,last):
            raise ValueError("指定したフレーム範囲をBlenderで設定できません")
    if args.elbow_reference:
        from elbow import reference_constraints
        constraints = reference_constraints(read_json(args.elbow_reference),scene.frame_start,scene.frame_end,constraints)
    if cmd=="capture-elbow":
        from elbow import capture_reference
        sides = ("L","R") if args.side=="both" else (args.side,)
        result = capture_reference(r,scene.frame_start,scene.frame_end,sides,number(args.tolerance_deg,0,180,"tolerance_deg"))
    elif cmd=="record-motion":
        import base64
        from archive import capture
        with tempfile.TemporaryDirectory() as tmp:
            clip=Path(tmp)/"recording.gz"
            result=capture(r,clip,args.require_clear)
            doc={"format":book.FORMAT,"name":args.name,"recording":base64.b64encode(clip.read_bytes()).decode("ascii")}
            result["id"]=book.add(doc,root)
            result["name"]=args.name
    elif cmd=="capture":
        from archive import capture
        result = {}
        publish(out,lambda tmp:result.update(capture(r,tmp,args.require_clear)))
        out = None
    elif cmd=="replay":
        from archive import replay
        result = replay(r,args.clip)
    elif cmd in ("map","prepare"):
        import character
        rules=character.resolve(action_meta(r).get("body_fit"),constraints or {})
        result=r.summary(rules.get("body_type","auto"))
        from audit import com_coverage
        result["com"]=com_coverage(r,character.check_markers(r,rules.get("com_landmarks",{})))
        result["character_limits"]=rules.get("character_limits",{})
        result["limit_scope"]="character" if result["character_limits"] else "standard_only"
    elif cmd=="calibrate-legs":
        from legs import sample_profile
        result = sample_profile(r,read_json(args.neutral_frames),scene)
    elif cmd=="generate":
        if args.fit_body:
            if doc or args.performance:raise ValueError("体格別生成は組み込みの単独動作用です")
            from body_motion import generate_fit
            a=generate_fit(r,seq,constraints or {})
        elif doc and "recording" in doc:
            import base64
            from archive import replay
            with tempfile.TemporaryDirectory() as tmp:
                clip=Path(tmp)/"track.gz"
                clip.write_bytes(base64.b64decode(doc["recording"],validate=True))
                replay(r,clip)
            a=r.obj.animation_data.action
        elif doc and "sequence" not in doc:
            from study import generate_recipe
            a=generate_recipe(r,doc)
        else:a = generate(r,seq)
        result = {"action":a.name,"frames":[scene.frame_start,scene.frame_end],"sequence":seq,
                  "bundled_actor":r.obj.get("hm_actor"),"white_figure":bool(r.obj.get("white_figure")),
                  "unknown":action_meta(r).get("unknown",[])}
        if args.fit_body:
            if not args.preview:
                from body_motion import evaluate_fit
                result["check"],result["attempts"]=evaluate_fit(r,seq,source,constraints or {},style)
                result["status"]=result["check"]["coverage"]["status"]
            result["action"]=r.obj.animation_data.action.name
            result["body_fit"]=action_meta(r)["body_fit"]
            result["human_review"]=None
            if not args.preview:
                check=result["check"]
                result["numeric_checks_passed"]=bool(not result["body_fit"].get("partial_fit")
                    and not check["issues"] and not check["coverage"]["missing"]
                    and check["coverage"]["status"]=="measured")
            result["body_profile"]=r.summary((constraints or {}).get("body_type","auto"))["body_profile"]
        if seq[0]["motion"] in GRASPS and not args.preview:
            result["check"]=inspect(r,constraints=constraints,style=style,meshes=not args.no_mesh)
            result["numeric_checks_passed"]=result["check"]["coverage"]["status"]=="measured" and not result["check"]["issues"]
            result["human_review"]=None
        if heads:result["heads"]=r.obj["hm_proportion"]
        if action_meta(r).get("acting"):result["acting"]=action_meta(r)["acting"]
        if doc:
            token=book.signature(doc)
            a["hm_recipe_id"]=token
            result.update(id=token,name=doc["name"],human_review=None,status="preview")
            if not args.preview:
                review=repair(r,{**(constraints or {}),"half_frames":True},doc.get("style",style),not args.no_mesh)
                final=review["after" if review["accepted"] else "before"]
                summary=dict(status=review["status"],actor=model if not args.input else "external",
                    before=len(review["before"]["issues"]),findings=len(final["issues"]),coverage=final["coverage"],
                    metrics=final["metrics"],human_review=None)
                result.update(action=review["active_action"],status=review["status"],review=review,check=summary)
                book.remember(root,token,summary)
    elif cmd=="inspect" and args.hand_only:
        from hand_audit import inspect_hand
        result=inspect_hand(r,args.hand_only,style,constraints=constraints,no_mesh=args.no_mesh)
    elif cmd=="inspect": result = inspect(r,constraints=constraints,style=style,meshes=not args.no_mesh,
                                           leg_rest_axes=args.leg_rest_axes)
    elif cmd=="correct":
        record=(lambda report:review.capture(r,report)) if review_path else None
        if args.fit_body:
            from body_repair import correct_support
            result=correct_support(r,constraints,style,record)
        else:
            result = repair(r,constraints,style,not args.no_mesh,only_elbows=args.only_elbow_guides,
                            only_wrist=args.only_wrist,record_source=record)
        if args.only_wrist:result["only_wrist"]=args.only_wrist
        # The output copy can be restored idempotently even when it already
        # carries the original Action. Never change this marker in the input file.
        r.obj["hm_original_action"] = result["original_action"]
        if result["original_slot"]: r.obj["hm_original_slot"]=result["original_slot"]
    else:
        result=take_state.restore(r)
    if calibration is not None:
        result["calibration"]=calibration
        result["auto_rig"]=bool(r.obj.get("hm_auto_rig"))
        result["mapped"]=r.names
        result["human_review"]=None
        if cmd=="generate" and not args.preview and "numeric_checks_passed" not in result:
            result["numeric_checks_passed"]=bool(not result["check"]["issues"]
                and not result["check"]["coverage"]["missing"]
                and result["check"]["coverage"]["status"]=="measured")
    if source and r.obj.animation_data:
        # A recipe can add a correction on top of a generated Action. Attach
        # the source to its direct successor, never to the user's own Action.
        current=r.obj.animation_data.action
        if cmd=="correct" and args.leg_profile and current and current.name==source["action"]:
            take_state.restore_profile(r,source)
        if current and current.name!=source["action"]:
            if current.get("hm_original_action")!=source["action"]:
                current=bpy.data.actions.get(current.get("hm_original_action",""))
            if current and current.get("hm_original_action")==source["action"]:
                take_state.remember(current,source)
    if review_path:
        if cmd=="inspect":
            review.capture(r,result)
        elif result["accepted"]:
            review.capture(r,result["after"])
        result["review_index"]=review.index(r,result)
    if out:
        publish(out,lambda tmp:bpy.ops.wm.save_as_mainfile(filepath=str(tmp),copy=True,compress=True))
    if review_path:
        publish(review_path,lambda tmp:tmp.write_text(review.page(result["review_index"]),"utf8"))
    if rep: publish(rep,lambda tmp:tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),"utf8"))
    if review_path:result.pop("review_index",None)
    if cmd=="inspect" and not rep: result = {k:v for k,v in result.items() if k!="issues"} | {"findings":len(result["issues"])}
    if cmd=="correct": result = {k:v for k,v in result.items() if k not in ("before","after")}
    if cmd=="generate":result={k:v for k,v in result.items() if k not in ("review","check","calibration")}
    if not rep or cmd in ("correct","generate","restore"): print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
