"""Blender extension interface; the same offline CLI powers the skill and the panel."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid
import bpy
from .scripts import inspection_ui as ui
from .scripts.action_guard import require_compatible_file
from bpy.props import IntProperty, CollectionProperty, BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty


class HMMotion(bpy.types.PropertyGroup):
    token: StringProperty()
    state: StringProperty()
    title: StringProperty()


class HMSettings(bpy.types.PropertyGroup):
    inspection: PointerProperty(type=ui.Options)
    entries: CollectionProperty(type=HMMotion)
    selected: IntProperty(default=0,min=0)
    recipe_name: StringProperty(name="動作の名前",default="私の動作")
    recipe_path: StringProperty(name="受け取るファイル",subtype="FILE_PATH")
    draft: PointerProperty(type=bpy.types.Text,name="編集中の動作")
    limb: EnumProperty(name="部位",items=[(role+"."+s,label+part,"") for role,part in (("hand","手首"),("foot","足首"),("shin","膝")) for s,label in (("R","右"),("L","左"))])
    reference_height: FloatProperty(name="基準身長",min=.05,max=100,default=1.71,subtype="DISTANCE")
    plane: EnumProperty(name="接触面",items=[("up","上面（床・机）",""),("front","正面の壁",""),("left","左側面",""),("right","右側面","")])
    palm: EnumProperty(name="手のひら",items=[("auto","自然な向き",""),("down","下",""),("up","上",""),("front","正面",""),("in","内側","")])
    quick: BoolProperty(name="試し再生だけ（検査・補正は後で）",default=False)
    replace: BoolProperty(name="同名の個人版を切り替える",default=False)
    prompt: StringProperty(name="動作",default="右手のひらを上に向ける")
    performance: EnumProperty(name="演技の質",items=[("prompt","文章の指定","区間ごとの指定を使う"),
        ("neutral","標準","元の動き"),("powerful","力強く","踏み込みと腕の加速を強調"),
        ("fluid","しなやかに","胴から腕へ続く動きと手先の弧を強調")],default="prompt")
    performance_amount: FloatProperty(name="演技の強さ",default=1.0,min=0.0,max=1.0,subtype="FACTOR")
    sample: BoolProperty(name="同梱の人物を使う",default=True)
    rate: EnumProperty(name="生成時のコマ数",items=[(k,k+" fps","同梱モデルの新規生成用") for k in ("24","30","60")],default="24")
    actor: EnumProperty(name="同梱モデル",items=[("auto","文章の指定","女性・男性を動作の文章で指定"),
        ("female","女性モデル","襟付きシャツとジーンズの女性"),("male","男性モデル","普段着の男性"),
        ("white-female","白い人形（女性型）","顔や服のない動作確認用の素体"),
        ("white-male","白い人形（男性型）","顔や服のない動作確認用の素体")],default="auto")
    folder: StringProperty(name="保存先",subtype="DIR_PATH",default="//")
    fit_body: BoolProperty(name="体格に合わせる",default=False,description="人物の寸法を計測し、歩行・立ち演技・バク転を生成。検査と支持足の滑りの補正にも使用")
    body_type: EnumProperty(name="体格の目安",items=[("auto","外形から推定",""),
        ("realistic","写実",""),("anime","アニメ",""),("stylized","デフォルメ","")],default="auto")
    auto_rig: BoolProperty(name="選択メッシュに骨とウェイトを作成",default=False,description="正面−Y、上Zの全身単一メッシュ。旧リグのない場面が対象。別ファイルで校正")
    auto_scan: BoolProperty(name="変形と接触を試して生成",default=False,description="静止したFK人物で範囲を推定。校正済みなら再利用")
    contract: StringProperty(name="人物設定 JSON",subtype="FILE_PATH")
    strict_actor: BoolProperty(name="作品の可動域指定を必須にする",default=False)
    bake: BoolProperty(name="制御リグを独立したFK複製に変換",default=False)
    leg_profile: StringProperty(name="脚の校正JSON",subtype="FILE_PATH")
    leg_rest_axes: BoolProperty(name="脚を骨軸で比較（検査のみ）",default=False,
        description="校正のない外部FK用。骨格の前方を脚に投影します。本人の中立角は未測定です")
    elbow_reference: StringProperty(name="参照する肘軌道JSON",subtype="FILE_PATH")
    elbow_side: EnumProperty(name="記録する腕",items=[("R","右",""),("L","左",""),("both","両側","")],default="R")
    only_elbows: BoolProperty(name="補正を肘軌道に限定",default=False)
    result: StringProperty(name="結果",subtype="FILE_PATH")
    status: StringProperty(name="状態")


class HMRun(bpy.types.Operator):
    bl_idname = "hm.motion_run"
    bl_label = "人体動作を処理"
    kind: EnumProperty(items=[("map","骨の対応",""),("generate","生成",""),("gallery","動作見本集",""),("inspect","検査",""),("correct","補正",""),
                              ("restore","元Actionの復元",""),("capture-elbow","肘軌道の記録",""),
                              ("catalog","一覧",""),("adopt","採用",""),("record-motion","記録",""),
                              ("import-motion","読み込み",""),("export-motion","書き出し",""),
                              ("draw","カーソルから生成",""),("try","選択から生成",""),("fork","複製して編集","")])
    _timer = None

    def execute(self,context):
        cfg = context.scene.hm_settings
        session=context.window_manager.hm_inspection
        if session.busy:
            self.report({"WARNING"},"前の処理が終わるまでお待ちください")
            return {"CANCELLED"}
        self._owner=context.scene
        if self.kind=="correct" and session.summary and session.source!=ui.identity(context.scene,ui.target_rig(context)):
            self.report({"WARNING"},"人物、動作のキー、または再生範囲が変わりました。対象を再検査してください")
            return {"CANCELLED"}
        if self.kind in ("inspect","correct","map","restore"):
            session.summary=session.path=""
            session.items.clear()
            cfg.status=cfg.result=""
        folder = Path(bpy.path.abspath(cfg.folder)).absolute()
        if not folder.is_dir():
            self.report({"ERROR"},"保存先フォルダを選択してください"); return {"CANCELLED"}
        try:self._temp = tempfile.TemporaryDirectory(prefix=".motion-job-",dir=folder)
        except OSError:
            self.report({"ERROR"},"保存先に書き込めません。別のフォルダを選択してください")
            return {"CANCELLED"}
        tag = self.kind+"-"+uuid.uuid4().hex[:8]
        self._report = folder/(tag+".json")
        self._out = folder/(tag+".blend")
        command={"try":"generate","draw":"generate","fork":"export-motion"}.get(self.kind,self.kind)
        if command=="export-motion":self._out=folder/(tag+".hmotion.json")
        script = Path(__file__).parent/"scripts/motion.py"
        args = [bpy.app.binary_path,"-b","--factory-startup","--offline-mode","--disable-autoexec",
                "--python-exit-code","1","-P",str(script),"--",command,"--report",str(self._report)]
        try:
            if self.kind in ("adopt","try","export-motion","fork"):
                if cfg.selected>=len(cfg.entries):raise ValueError("一覧で動作を選んでください")
                row=cfg.entries[cfg.selected]
                if row.token:args+=["--id",row.token]
                elif self.kind=="try":args+=["--text",row.title]
                else:raise ValueError("基本動作は組み合わせ用のため、個別データのある項目を選んでください")
                if self.kind=="adopt" and cfg.replace:args+=["--replace"]
            if self.kind=="import-motion":args+=["--request",bpy.path.abspath(cfg.recipe_path)]
            if self.kind=="record-motion":args+=["--name",cfg.recipe_name]
            if self.kind=="draw":
                if not cfg.draft:raise ValueError("編集する動作がありません")
                data=Path(self._temp.name)/"request.json"
                data.write_text(cfg.draft.as_string(),"utf8")
                args+=["--request",str(data)]
            if command in ("map","inspect","correct"):
                args+=ui.options(context.scene,command,self._temp.name)
                if command!="map":
                    self._html=folder/(tag+".html")
                    args+=["--review",str(self._html)]
            if command in ("map","inspect","correct","restore","record-motion","capture-elbow") or command=="generate" and not cfg.sample:
                require_compatible_file()
                raw_mesh=self.kind=="generate" and cfg.fit_body and cfg.auto_rig and not cfg.sample
                rig=context.active_object if raw_mesh else ui.target_rig(context)
                if raw_mesh and (not rig or rig.type!="MESH"):raise ValueError("骨のない人物の全身メッシュを選択してください")
                if not rig:raise ValueError("人物のアーマチュアかスキンを選択してください")
                self._source="" if raw_mesh else ui.identity(context.scene,rig)
                if not raw_mesh and cfg.inspection.mapping and command not in ("map","inspect","correct"):
                    args+=["--mapping",bpy.path.abspath(cfg.inspection.mapping)]
                source = Path(self._temp.name)/"scene.blend"
                if bpy.ops.wm.save_as_mainfile(filepath=str(source),copy=True,relative_remap=True)!={"FINISHED"}:
                    raise ValueError("作業用コピーを保存できません")
                args += ["--input",str(source)]
                if raw_mesh:args+=["--auto-rig","--mesh",rig.name]
                else:args+=["--armature",rig.name]
                if self.kind=="generate" and cfg.fit_body and cfg.auto_scan:args+=["--auto-calibrate"]
            if self.kind=="gallery":
                if cfg.actor!="auto": args += ["--actor",cfg.actor]
                else: args += ["--text",cfg.prompt]
            if command=="generate":
                if self.kind=="generate":args += ["--text",cfg.prompt]
                if cfg.quick and not (cfg.fit_body and not cfg.sample and (cfg.auto_scan or cfg.auto_rig)):args+=["--preview"]
                if cfg.sample and cfg.actor!="auto": args += ["--actor",cfg.actor]
                if cfg.sample:args+=["--fps",cfg.rate]
                if cfg.performance!="prompt":
                    args += ["--performance",cfg.performance,"--performance-amount",str(cfg.performance_amount)]
            if cfg.leg_profile and (self.kind=="correct" or self.kind=="inspect" and cfg.inspection.part=="BODY" or command=="generate" and not cfg.sample):
                args += ["--leg-profile",bpy.path.abspath(cfg.leg_profile)]
            if self.kind=="inspect" and cfg.inspection.part=="BODY" and cfg.leg_rest_axes and not cfg.leg_profile:
                args += ["--leg-rest-axes"]
            if cfg.elbow_reference and self.kind in ("inspect","correct"):
                args += ["--elbow-reference",bpy.path.abspath(cfg.elbow_reference)]
                if self.kind=="correct" and cfg.only_elbows: args += ["--only-elbow-guides"]
            if self.kind=="capture-elbow": args += ["--side",cfg.elbow_side]
            if command in ("generate","export-motion","gallery","correct","restore"): args += ["--output",str(self._out)]
            fit=cfg.fit_body and (self.kind=="generate" and not cfg.sample or
                    self.kind=="inspect" and cfg.inspection.part=="BODY" or
                    self.kind=="correct" and cfg.inspection.fix=="AUTO")
            if fit or command=="map":
                rules=Path(bpy.path.abspath(cfg.contract)) if cfg.contract else None
                if not rules and bpy.data.filepath:
                    candidate=Path(bpy.data.filepath).with_suffix(".motion.json")
                    if candidate.is_file():rules=candidate
                if rules:
                    if rules.stat().st_size>16000000:raise ValueError("人物設定が大きすぎます")
                    source.with_suffix(".motion.json").write_bytes(rules.read_bytes())
                if cfg.body_type!="auto":args+=["--body-type",cfg.body_type]
                if cfg.strict_actor:args+=["--require-character-limits"]
            if fit:args+=["--fit-body"]
            elif cfg.bake and (command!="correct" or cfg.inspection.fix=="AUTO"): args += ["--bake-controls"]
            env = os.environ.copy()
            env.pop("OPENAI_API_KEY",None)
            env["PYTHONIOENCODING"]="utf-8"
            self._log = open(Path(self._temp.name)/"blender.log","wb")
            self._child = subprocess.Popen(args,stdout=self._log,stderr=subprocess.STDOUT,env=env,
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except Exception as exc:
            if hasattr(self,"_log"): self._log.close()
            self._temp.cleanup()
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}
        session.busy=True
        cfg.status = "処理中"
        if bpy.app.background:
            self._child.wait()
            return self.completed(context)
        self._timer = context.window_manager.event_timer_add(.25,window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self,context,event):
        if event.type=="ESC":
            self._child.terminate(); self._child.wait()
            self.finish(context)
            self._owner.hm_settings.status = "中断しました"
            return {"CANCELLED"}
        if event.type!="TIMER" or self._child.poll() is None: return {"PASS_THROUGH"}
        return self.completed(context)

    def completed(self,context):
        cfg = self._owner.hm_settings
        self._log.close()
        if self._child.returncode:
            lines = (Path(self._temp.name)/"blender.log").read_bytes().decode("utf8",errors="replace").splitlines()
            detail = ui.failure(lines)
            cfg.status = detail[:300]
            self.report({"ERROR"},cfg.status)
            self.finish(context); return {"CANCELLED"}
        try:
            result = json.loads(self._report.read_text("utf8"))
            if self.kind in ("inspect","correct"):
                ui.install(context.window_manager.hm_inspection,result["review_index"],self._source,self._html)
        except (ValueError,KeyError,OSError) as e:
            self.finish(context)
            cfg.status="検査結果を読み取れません "+str(e)
            self.report({"ERROR"},cfg.status)
            return {"CANCELLED"}
        cfg.result = str(self._out if self._out.exists() else self._report)
        if self.kind=="map":
            cfg.status=f'対応{len(result["mapped"])}・未確定{len(result["ambiguous"])}・未対応{len(result["missing"])}'
            body=result.get("body_profile",{})
            if body.get("head_units"):cfg.status+=f'　外形 約{body["head_units"]:.2f}頭身'
        elif self.kind=="catalog":
            cfg.entries.clear()
            cfg.selected=0
            for row in result["items"]:
                item=cfg.entries.add()
                item.token=row["id"] or ""
                item.state=row["status"]
                item.title=row["name"]
                label={"standard":"標準","personal":"採用","draft":"下書き","shared":"共有"}[item.state]
                item.name=f"{label}  {item.title}  {item.token[:7]}"
            cfg.status=f"全{len(cfg.entries)}件。採用と数値検査は別に管理します"
        elif self.kind=="fork":
            doc=json.loads(self._out.read_text("utf8"))
            doc["parent"]=result["id"]
            doc["name"]=cfg.recipe_name
            doc.pop("words",None)
            edit_text(cfg,doc,new=True)
            cfg.status="複製しました。編集してから生成してください"
        elif self.kind=="adopt":
            cfg.replace=False
            cfg.prompt=result["name"]
            cfg.status="個人版に採用しました。一覧を更新してください"
        elif self.kind in ("record-motion","import-motion"):
            cfg.status="保存しました。一覧を更新し、選んで試してください"
        elif "check" in result:
            check=result["check"]
            cfg.status=f"指摘{check['findings']}件・必須不足{len(check['coverage']['missing'])}件・未実施{len(check['coverage'].get('unmeasured',[]))}項目。要目視"
            if result.get("body_fit",{}).get("partial_fit")=="arms_only_unmeasured_shift":
                cfg.status="腕の交差のみ補正・重心は未測定。"+cfg.status
        elif self.kind=="inspect":
            missing=len(result.get("coverage",{}).get("missing",[]))
            skipped=len(result.get("coverage",{}).get("unmeasured",[]))
            cfg.status = f"{result['frame_count']}コマ・指摘{len(result['issues'])}件・必須不足{missing}件・未実施{skipped}項目。要目視"
        elif self.kind=="correct":
            cfg.status = {"improved":"改善候補を別ファイルに保存しました",
                          "already_clear":"測定範囲に指摘がなく、原作を維持しました",
                          "unverified":"未測定の項目があり、原作を維持しました"}.get(result["status"],"改善を確認できず元Actionが有効です")
        elif self.kind=="capture-elbow":
            cfg.status = f"肘軌道を{len(result['samples'])}フレーム記録しました（未計測{len(result['skipped'])}件）"
        else: cfg.status = "保存しました"
        audit = (result.get("check") or result) if self.kind in ("inspect","generate") else result.get("after" if result.get("accepted") else "before",{})
        legs = audit.get("coverage",{}).get("leg_reference") if audit else None
        if legs and legs.get("basis")=="rest_segments":
            cfg.status = "脚は骨軸比較・中立未測定　" + cfg.status
        if legs and legs["status"]!="complete":
            cfg.status = f"脚の比較不足 {legs['compared']}/{legs['expected']}・" + cfg.status
        self.finish(context)
        return {"FINISHED"}

    def finish(self,context):
        context.window_manager.hm_inspection.busy=False
        if self._timer: context.window_manager.event_timer_remove(self._timer)
        self._log.close()
        self._temp.cleanup()
        if context.area: context.area.tag_redraw()


class HMPanel(bpy.types.Panel):
    bl_label = "人体動作"
    bl_idname = "HM_PT_motion"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "人体動作"

    def draw(self,context):
        cfg = context.scene.hm_settings
        layout = self.layout
        layout.enabled=not context.window_manager.hm_inspection.busy
        layout.prop(cfg,"folder")
        if cfg.status and (cfg.status=="処理中" or not context.window_manager.hm_inspection.summary):
            ui.lines(layout,context,cfg.status)
        if cfg.result:layout.prop(cfg,"result")
        ui.draw(layout,context)


class HMGenerate(bpy.types.Panel):
    bl_label="動作を生成"
    bl_idname="HM_PT_generate"
    bl_space_type="VIEW_3D"
    bl_region_type="UI"
    bl_category="人体動作"
    bl_options={"DEFAULT_CLOSED"}

    def draw(self,context):
        cfg=context.scene.hm_settings
        layout=self.layout
        layout.prop(cfg,"sample")
        if cfg.sample:
            layout.prop(cfg,"actor")
            layout.prop(cfg,"rate")
        layout.prop(cfg,"prompt")
        layout.prop(cfg,"performance")
        if cfg.performance in ("powerful","fluid"): layout.prop(cfg,"performance_amount",slider=True)
        if not cfg.sample:layout.prop(cfg,"fit_body")
        if cfg.fit_body:
            layout.prop(cfg,"body_type")
            if not cfg.sample:
                layout.prop(cfg,"auto_rig")
                if not cfg.auto_rig:layout.prop(cfg,"auto_scan")
            layout.prop(cfg,"contract")
            layout.prop(cfg,"strict_actor")
            if not cfg.sample:
                ui.lines(layout,context,"単独の動作を入力。例　歩く／しゃがむ／首をかしげる／右手を開く")
                ui.lines(layout,context,"既存の演技があるときは先に「今の作品を検査」")
        else:layout.prop(cfg,"bake")
        if not cfg.sample:
            layout.prop(cfg,"leg_profile")
            if not cfg.leg_profile:layout.prop(cfg,"leg_rest_axes")
        layout.operator("hm.motion_run",text="別ファイルに動作を生成",icon="ACTION").kind="generate"
        if cfg.sample: layout.operator("hm.motion_run",text="同梱モデルの動作見本集を作る",icon="SCENE_DATA").kind="gallery"
        if cfg.status:ui.lines(layout,context,cfg.status)
        if cfg.result:layout.prop(cfg,"result")


class HMGuide(bpy.types.Panel):
    bl_label="肘の軌道"
    bl_idname="HM_PT_guide"
    bl_space_type="VIEW_3D"
    bl_region_type="UI"
    bl_category="人体動作"
    bl_options={"DEFAULT_CLOSED"}

    def draw(self,context):
        cfg=context.scene.hm_settings
        layout=self.layout
        layout.prop(cfg,"elbow_side")
        layout.operator("hm.motion_run",text="現在の肘軌道を記録").kind="capture-elbow"
        layout.prop(cfg,"elbow_reference")
        if cfg.elbow_reference: layout.prop(cfg,"only_elbows")
        if cfg.status: layout.label(text=cfg.status)
        if cfg.result: layout.prop(cfg,"result")


def edit_text(cfg,doc,new=False):
    if new or not cfg.draft:cfg.draft=bpy.data.texts.new("Motion.hmotion.json")
    cfg.draft.from_string(json.dumps(doc,ensure_ascii=False,indent=2))
    cfg.draft.use_module=False


class HMEdit(bpy.types.Operator):
    bl_idname="hm.motion_edit"
    bl_label="動作データを編集"
    bl_options={"UNDO"}
    kind: EnumProperty(items=[("new","新規",""),("point","点を追加",""),("contact","接触を追加",""),("remove","点を消す","")])

    def execute(self,context):
        scene=context.scene
        cfg=scene.hm_settings
        try:
            if self.kind=="new":
                edit_text(cfg,dict(format="motion-recipe/1",name=cfg.recipe_name,seconds=3,tracks={}),True)
                cfg.status="時間を進め、空間にカーソルを置いて位置を記録します"
                return {"FINISHED"}
            if not cfg.draft:raise ValueError("動作を新規作成してください")
            doc=json.loads(cfg.draft.as_string())
            if "tracks" not in doc:raise ValueError("点の編集には軌道のある動作を選んでください")
            fps=scene.render.fps/scene.render.fps_base
            time=lambda f:(f-scene.frame_start)/fps
            t=time(scene.frame_current)
            if not 0<=t<=60:raise ValueError("開始から60秒以内に指定してください")
            x,y,z=scene.cursor.location/cfg.reference_height
            point=[round(v,6) for v in (x,-y,z)]
            role=cfg.limb
            doc["name"]=cfg.recipe_name
            if self.kind=="contact":
                if not scene.use_preview_range:raise ValueError("タイムラインで接触時間をプレビュー範囲にしてください")
                a,b=time(scene.frame_preview_start),time(scene.frame_preview_end)
                if not 0<=a<=b<=60:raise ValueError("接触区間は開始から60秒以内です")
                normal=dict(up=[0,0,1],front=[0,-1,0],left=[1,0,0],right=[-1,0,0])[cfg.plane]
                doc.setdefault("contacts",[]).append({"part":role,"point":point,"normal":normal,"from":a,"to":b,"fit_mm":35})
                doc["seconds"]=max(doc["seconds"],b)
            else:
                tr=doc["tracks"].setdefault(role,dict(path=[],fade=[.55,.55]))
                if tr.get("space") or tr.get("offset"):raise ValueError("物体相対の点はテキストエディターで編集してください")
                points={v[0]:v for v in tr["path"]}
                if self.kind=="remove":points.pop(t,None)
                else:
                    points[t]=[t,*point]
                    if role.startswith("hand"):
                        if cfg.palm!="auto":
                            tr["palm"]={"up":[0,0,1],"down":[0,0,-1],"front":[0,1,0],"in":[1 if role.endswith("R") else -1,0,0]}[cfg.palm]
                        else:tr.pop("palm",None)
                if not points:doc["tracks"].pop(role)
                else:
                    tr["path"]=sorted(points.values())
                    doc["seconds"]=min(60,max(doc["seconds"],t+.65))
            edit_text(cfg,doc)
            cfg.status=f"{role} の指定を更新しました（{t:.2f}秒）"
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}


class HMLibrary(bpy.types.Panel):
    bl_idname="HM_PT_library"
    bl_label="動作を追加・再利用"
    bl_space_type="VIEW_3D"
    bl_region_type="UI"
    bl_category="人体動作"
    bl_options={"DEFAULT_CLOSED"}

    def draw(self,context):
        cfg=context.scene.hm_settings
        layout=self.layout
        def button(row,key,text):
            row.operator("hm.motion_run",text=text).kind=key
        layout.prop(cfg,"recipe_name")
        button(layout,"record-motion","現在の再生区間を下書きに録画")
        b=layout.box()
        b.operator("hm.motion_edit",text="空の軌道を作る").kind="new"
        b.prop(cfg,"draft")
        if cfg.draft:
            b.label(text="床中央が原点、手前 −Y が正面")
            b.prop(cfg,"reference_height")
            row=b.row(align=True)
            row.prop(cfg,"limb",text="")
            if cfg.limb.startswith("hand"):row.prop(cfg,"palm",text="")
            row=b.row(align=True)
            row.operator("hm.motion_edit",text="現在の3Dカーソルを記録").kind="point"
            row.operator("hm.motion_edit",text="点を削除").kind="remove"
            b.prop(cfg,"plane")
            b.operator("hm.motion_edit",text="プレビュー区間の接触を指定").kind="contact"
            button(b,"draw","編集中の動作で生成")
        if cfg.sample or not cfg.fit_body or not (cfg.auto_rig or cfg.auto_scan):layout.prop(cfg,"quick")
        layout.prop(cfg,"recipe_path")
        button(layout,"import-motion","共有ファイルを取り込む")
        button(layout,"catalog","一覧を更新")
        if cfg.entries:
            layout.template_list("UI_UL_list","motions",cfg,"entries",cfg,"selected",rows=5)
            row=layout.row(align=True)
            button(row,"try","選んで試す")
            button(row,"fork","複製して編集")
            layout.prop(cfg,"replace")
            row=layout.row(align=True)
            button(row,"adopt","個人版に採用")
            button(row,"export-motion","書き出す")
        if cfg.status:layout.label(text=cfg.status)
        if cfg.result:layout.prop(cfg,"result")


CLASSES = (*ui.CLASSES,HMMotion,HMSettings,HMRun,HMEdit,HMPanel,HMGenerate,HMGuide,HMLibrary)


@bpy.app.handlers.persistent
def clear_inspection(_):
    for wm in bpy.data.window_managers:
        session=wm.hm_inspection
        session.summary=session.path=session.source=""
        session.items.clear()
        session.busy=False


def register():
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.hm_settings = PointerProperty(type=HMSettings)
    bpy.types.WindowManager.hm_inspection=PointerProperty(type=ui.Session,options={"SKIP_SAVE"})
    bpy.app.handlers.load_post.append(clear_inspection)


def unregister():
    if clear_inspection in bpy.app.handlers.load_post:bpy.app.handlers.load_post.remove(clear_inspection)
    del bpy.types.WindowManager.hm_inspection
    del bpy.types.Scene.hm_settings
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)
