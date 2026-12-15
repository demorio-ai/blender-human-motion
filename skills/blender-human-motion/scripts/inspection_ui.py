"""Inspection controls for the Blender sidebar. No access to the user's Action is needed to navigate."""
from pathlib import Path
import json
import math
import unicodedata

import bpy
from bpy.props import BoolProperty,EnumProperty,FloatProperty,StringProperty,IntProperty,CollectionProperty
from .triage import fmt
from .action_guard import action_signature

ZONES=("thumb","index","middle","ring","pinky","palm")
FACES=[(key,key,"箱のローカル軸") for key in ("-X","+X","-Y","+Y","-Z","+Z")]


class Options(bpy.types.PropertyGroup):
    scope: EnumProperty(name="検査範囲",items=[("ALL","再生範囲","シーンの開始から終了まで"),
        ("POSE","今のポーズ","現在の整数コマだけを検査"),("PREVIEW","プレビュー範囲","タイムラインで指定した区間")])
    part: EnumProperty(name="検査対象",items=[("BODY","全身",""),("R","右手の指だけ","手だけのリグにも対応"),
        ("L","左手の指だけ","手だけのリグにも対応")])
    extra: BoolProperty(name="検査条件を指定")
    mapping: StringProperty(name="骨の対応表",subtype="FILE_PATH")
    digits: BoolProperty(name="指どうしの交差を詳しく調べる")
    floor: BoolProperty(name="床に近い足裏のずれを調べる")
    height: FloatProperty(name="床の高さ Z",subtype="DISTANCE",precision=4)
    grip: BoolProperty(name="箱の持ち方を調べる")
    target: StringProperty(name="箱")
    held: BoolProperty(name="指と物の距離・ずれを調べる")
    held_name: StringProperty(name="持つ物")
    held_side: EnumProperty(name="持つ手",items=[("R","右手",""),("L","左手","")])
    held_thumb: BoolProperty(name="親指",default=True)
    held_index: BoolProperty(name="人差し指",default=True)
    held_middle: BoolProperty(name="中指",default=True)
    held_ring: BoolProperty(name="薬指")
    held_pinky: BoolProperty(name="小指")
    held_palm: BoolProperty(name="手のひら")
    held_gap: FloatProperty(name="距離の上限 mm",default=2,min=.001,max=1000,precision=3)
    held_slip: FloatProperty(name="ずれの上限 mm",default=2,min=.001,max=1000,precision=3)
    face: EnumProperty(name="右手の面",items=FACES,default="-X")
    thumb: EnumProperty(name="親指の面",items=[("SAME","各手と同じ","")]+FACES,default="+Z")
    band: FloatProperty(name="面からの幅 mm",default=3,min=.001,max=1000,precision=3)
    area: FloatProperty(name="各部の最小 mm²",default=1,min=.001,max=100000,precision=3)
    density: EnumProperty(name="間の検査",items=[("AUTO","標準","整数コマと対応するキーの時刻。条件に応じて細分化"),
        ("HALF","半コマも含む",""),("120","毎秒120点以上",""),("240","毎秒240点以上","")])
    fix: EnumProperty(name="補正対象",items=[("AUTO","全身の候補",""),("R","右手首だけ","単独の曲げ戻しに限定"),
                                           ("L","左手首だけ","単独の曲げ戻しに限定")])


def failure(output):
    # Blender appends "Error: script failed" after a more useful Python exception.
    for line in reversed(output):
        if "script failed" in line or "Error:" not in line and "error:" not in line:continue
        if "PermissionError:" in line:
            return "書き込み先の権限を確認してください。個人ライブラリの保存先は HM_LIBRARY で指定できます"
        if "MappingError:" in line:
            return "「骨の対応と脚の基準」で対応表を確認してください。"+line.split("MappingError:",1)[1].strip()
        return line.split("Error:",1)[-1].strip() or "処理に失敗しました"
    return "入力と対象リグを確認してください"


def target_rig(context):
    ob=context.active_object
    if ob and ob.name in context.scene.objects:
        candidates={mod.object for mod in ob.modifiers if mod.type=="ARMATURE" and mod.object}
        if ob.parent and ob.parent.type=="ARMATURE":candidates.add(ob.parent)
        if ob.type!="ARMATURE" and len(candidates)>1:return None
        rig=ob if ob.type=="ARMATURE" else ob.find_armature()
        if rig and context.scene.objects.get(rig.name)==rig:return rig
        return None
    rigs=[o for o in context.scene.objects if o.type=="ARMATURE"]
    return rigs[0] if len(rigs)==1 else None


def bounds(scene,opt):
    if opt.scope=="POSE":
        if scene.frame_subframe:raise ValueError("ポーズ検査は整数コマに移動してから実行してください")
        return scene.frame_current,scene.frame_current
    if opt.scope=="PREVIEW":
        if not scene.use_preview_range:raise ValueError("タイムラインでプレビュー範囲を設定してください")
        return scene.frame_preview_start,scene.frame_preview_end
    return scene.frame_start,scene.frame_end


def options(scene,kind,temp):
    cfg=scene.hm_settings
    opt=cfg.inspection
    args=[]
    if opt.mapping:args+=["--mapping",bpy.path.abspath(opt.mapping)]
    if kind=="map":return args
    start,end=bounds(scene,opt)
    if kind=="correct":
        if opt.scope!="ALL" or opt.part!="BODY" or cfg.leg_rest_axes and not cfg.leg_profile:
            raise ValueError("補正は全身の再生範囲で行います。脚の骨軸比較は検査専用です")
        if opt.fix!="AUTO":
            if cfg.elbow_reference and cfg.only_elbows:
                raise ValueError("手首の単独補正はFK複製や肘だけの補正と併用できません")
            args+=["--only-wrist",opt.fix]
    else:
        args+=["--start",str(start),"--end",str(end)]
        if opt.part!="BODY":
            args+=["--hand-only",opt.part]
            if cfg.elbow_reference:raise ValueError("片手検査では肘軌道の指定を外してください")
    doc={}
    if opt.density=="HALF":doc["half_frames"]=True
    if opt.density.isdigit():doc["sample_hz"]=int(opt.density)
    if opt.digits:doc["check_digit_surfaces"]=True
    if opt.floor and opt.part=="BODY":
        doc.update(floor_z=opt.height,check_sole_patches=True)
    if opt.grip:
        box=scene.objects.get(opt.target)
        if not box or box.type!="MESH":raise ValueError("検査する直方体のメッシュを選んでください")
        if opt.thumb!="SAME" and opt.thumb[-1]==opt.face[-1]:
            raise ValueError("親指は隣り合う面または「各手と同じ」を選んでください")
        q=dict(start=start,end=end,object=box.name,right_face=opt.face,band_mm=opt.band,min_area_mm2=opt.area)
        if opt.thumb!="SAME":q["thumb_face"]=opt.thumb
        doc["box_grasps"]=[q]
    if opt.held:
        item=scene.objects.get(opt.held_name)
        if not item or item.type!="MESH":raise ValueError("持つ物のメッシュを選んでください")
        chosen=[k for k in ZONES if getattr(opt,"held_"+k)]
        if not chosen:raise ValueError("物に触れ続ける指か手のひらを選んでください")
        side=opt.held_side if opt.part=="BODY" else opt.part
        doc["object_grips"]=[dict(object=item.name,side=side,digits=chosen,start=start,end=end,
                                  gap_mm=opt.held_gap,slip_mm=opt.held_slip)]
    if doc:
        path=Path(temp)/"checks.json"
        path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False),"utf8")
        args+=["--constraints",str(path)]
    return args


class Finding(bpy.types.PropertyGroup):
    detail: StringProperty()


class Session(bpy.types.PropertyGroup):
    # WindowManager data is transient. Never store inspection rows in a .blend.
    items: CollectionProperty(type=Finding)
    selected: IntProperty(min=0)
    summary: StringProperty()
    source: StringProperty()
    path: StringProperty()
    expanded: BoolProperty(name="検査条件を開く")
    busy: BoolProperty()


def target_id(scene,rig):
    if not rig:return ""
    ad=rig.animation_data
    return json.dumps([scene.session_uid,rig.session_uid,ad.action.session_uid if ad and ad.action else None,
                       ad.action_slot.identifier if ad and ad.action_slot else None])


def identity(scene,rig):
    if not rig:return ""
    ad=rig.animation_data
    signature=action_signature(ad.action,ad.action_slot) if ad and ad.action else None
    return target_id(scene,rig)+"|"+json.dumps([scene.frame_start,scene.frame_end,signature])


def same_target(scene,rig,source):
    # Sidebar redraws occur on every frame. Only hash the keys on execution.
    return bool(rig and target_id(scene,rig)==source.partition("|")[0])


def install(session,index,identity_key,path):
    session.items.clear()
    session.selected=0
    session.expanded=False
    session.source=identity_key
    session.path=str(path)
    for group in index["takes"][0]["groups"]:
        item=session.items.add()
        item.name=f'F{fmt(group["peak"])}  {group["title"]}'
        item.detail=json.dumps(group,ensure_ascii=False)
    def counts(t):
        return dict(shape_note=t.get("shape_note",""),contacts=t.get("contacts",[]),
                    **{k:t[k] for k in ("observations","samples","warnings","missing","unmeasured")})
    info={k:v for k,v in index.items() if k!="takes"}
    info.update(takes=[counts(t) for t in index["takes"]])
    grips=index["takes"][0]["grips"]
    if len(grips)==1:
        zones=grips[0]["zones"]
        ok=[z["key"] for z in zones if z["state"]=="範囲内"]
        if len(zones)==12 and sorted(ok)==["thumb.L","thumb.R"] and sum(z["state"]=="不足" for z in zones)==10:
            info["grip"]="両親指だけが箱の基準内"
        elif any(z["state"]=="未測定" for z in zones):
            info["grip"]="箱の面を十分に測れません"
        else:
            info["grip"]=f"箱の基準内 {len(ok)} / {len(zones)}部位"
    session.summary=json.dumps(info,ensure_ascii=False)


class HMGoto(bpy.types.Operator):
    bl_idname="hm.goto_finding"
    bl_label="検査した時刻を開く"
    bl_description="コマ間も含めて元のシーンの再生位置だけを移動します"
    at: EnumProperty(items=[("start","開始",""),("peak","最大",""),("end","終了","")],default="peak")

    def execute(self,context):
        s=context.window_manager.hm_inspection
        if s.busy or s.selected>=len(s.items) or not s.summary:return {"CANCELLED"}
        if s.source!=identity(context.scene,target_rig(context)):
            self.report({"WARNING"},"対象またはActionが変わりました。もう一度検査してください")
            return {"CANCELLED"}
        t=json.loads(s.items[s.selected].detail)[self.at]
        context.scene.frame_set(math.floor(t),subframe=t%1)
        return {"FINISHED"}


class HMReport(bpy.types.Operator):
    bl_idname="hm.open_inspection"
    bl_label="骨格と検査結果を見る"
    bl_description="この検査で書き出したHTMLをブラウザーで開きます"

    def execute(self,context):
        path=Path(context.window_manager.hm_inspection.path)
        if path.suffix!=".html" or not path.is_file():
            self.report({"WARNING"},"検査結果が移動または削除されています")
            return {"CANCELLED"}
        return bpy.ops.wm.url_open(url=path.as_uri())


def lines(layout,context,message):
    width=max(12,int((context.region.width/bpy.context.preferences.system.ui_scale-82)/6.35))
    for line in message.replace("、"," ").splitlines():
        line=line.strip()
        while line:
            used=0
            end=break_at=0
            for i,ch in enumerate(line):
                used+=2 if unicodedata.east_asian_width(ch) in "AWF" else 1
                if used>width:break
                end=i+1
                if ch in " 。をとでにはがの" and used>=width*.55:break_at=end
            if end<len(line) and break_at:end=break_at
            layout.label(text=line[:end].rstrip())
            line=line[end:].lstrip()


def results(layout,context):
    s=context.window_manager.hm_inspection
    if not s.summary or s.busy:return
    info=json.loads(s.summary)
    box=layout.box()
    first,last=info["frames"]
    src=info["takes"][0]
    final=info["takes"][-1]
    extent="F"+str(first)+(f"〜{last}" if first!=last else "")
    lines(box,context,f'検査時の記録  {extent}  {src["samples"]}時点')
    lines(box,context,info["rig"]+"\n"+(info["source"] or "静止姿勢"))
    if info.get("grip"):lines(box,context,info["grip"])
    if info["correct"]:
        if info["accepted"]:
            lines(box,context,f'別ファイルの指摘 {src["observations"]} → {final["observations"]}  新規 {info["introduced"]}')
            lines(box,context,"変更した骨  "+" / ".join(info["changed"]))
        else:lines(box,context,info["reason"] or "出力でも元のActionを維持")
    box.operator("hm.open_inspection",text="骨格と結果を比較" if info.get("accepted") else "骨格と検査結果を見る",icon="URL")
    if first==last:
        lines(box,context,f'このポーズの指摘 {src["observations"]}件')
    else:lines(box,context,f'元の指摘 {src["observations"]}件を {len(s.items)}区間に整理')
    if s.items:
        box.template_list("UI_UL_list","findings",s,"items",s,"selected",rows=min(4,len(s.items)))
        if s.selected<len(s.items):
            row=json.loads(s.items[s.selected].detail)
            lines(box,context,row["title"]+"\n"+row["bone"])
            if first!=last:lines(box,context,'F'+fmt(row["start"])+'〜'+fmt(row["end"])+'  最大 F'+fmt(row["peak"]))
            lines(box,context,row["reading"])
            lines(box,context,row["cause"])
            lines(box,context,row["fix"])
            if same_target(context.scene,target_rig(context),s.source):
                bar=box.row(align=True)
                buttons=(("start","開始"),("peak","最大へ"),("end","終了")) if first!=last else (("peak","検査したコマに戻る"),)
                for k,title in buttons:
                    bar.operator("hm.goto_finding",text=title).at=k
            else:lines(box,context,"対象が変わりました。再検査してください")
    lines(box,context,f'必須不足 {len(src["missing"])}  未実施 {len(src["unmeasured"])}')
    for q in src.get("contacts",[]):
        lines(box,context,q["title"])
        for z in q["zones"]:lines(box,context,z["text"])
    if src.get("shape_note"):lines(box,context,src["shape_note"])
    for warning in src["warnings"][:4]:lines(box,context,warning)
    if len(src["warnings"])>4:lines(box,context,"ほかの注意点は検査結果の詳細へ")
    lines(box,context,"演技の自然さは目視で確認")

def draw_config(layout,context):
    scene=context.scene
    cfg=scene.hm_settings
    opt=cfg.inspection
    rig=target_rig(context)
    box=layout.box()
    box.label(text="開いている作品",icon="ARMATURE_DATA")
    if rig:
        ad=rig.animation_data
        lines(box,context,rig.name+"\n"+(ad.action.name if ad and ad.action else "Actionなし"))
    else:lines(box,context,"人物の骨格かメッシュを選択")
    box.prop(opt,"part")
    box.prop(opt,"scope")
    try:
        a,b=bounds(scene,opt)
        box.label(text="F"+str(a) if a==b else f"F{a}〜{b}  {b-a+1}コマ")
    except ValueError as e:lines(box,context,str(e))
    box.prop(opt,"held")
    if opt.held:
        lines(box,context,"持ち続ける区間を指定。触れ続ける部位だけを選択")
        box.prop_search(opt,"held_name",scene,"objects")
        if opt.part=="BODY":box.prop(opt,"held_side")
        grid=box.grid_flow(columns=2,align=True)
        for key in ZONES:grid.prop(opt,"held_"+key)
        box.prop(opt,"held_gap")
        if opt.scope!="POSE":box.prop(opt,"held_slip")
        else:lines(box,context,"1コマでは距離だけを検査")
    box.prop(opt,"grip")
    if opt.grip:
        lines(box,context,"箱を持っている区間だけを指定")
        box.prop_search(opt,"target",scene,"objects")
        box.prop(opt,"face")
        lines(box,context,"左手は反対面（箱の軸）")
        box.prop(opt,"thumb")
        box.prop(opt,"band")
        box.prop(opt,"area")
    box.prop(opt,"digits")
    if opt.part=="BODY":
        box.prop(opt,"floor")
        if opt.floor:box.prop(opt,"height")
    box.prop(opt,"density")
    box.prop(opt,"extra",text="骨の対応と脚の基準",icon="TRIA_DOWN" if opt.extra else "TRIA_RIGHT",emboss=False)
    if opt.extra:
        box.prop(opt,"mapping")
        box.operator("hm.motion_run",text="骨の対応をJSONに保存").kind="map"
        if opt.part=="BODY":
            box.prop(cfg,"leg_profile")
            if not cfg.leg_profile:box.prop(cfg,"leg_rest_axes")
    elif opt.mapping or cfg.leg_profile or cfg.leg_rest_axes:
        lines(box,context,"骨または脚の設定あり")
    row=box.row()
    row.enabled=bool(rig)
    row.scale_y=1.3
    row.operator("hm.motion_run",text="今の作品を検査",icon="VIEWZOOM").kind="inspect"

def draw(layout,context):
    cfg=context.scene.hm_settings
    opt=cfg.inspection
    rig=target_rig(context)
    s=context.window_manager.hm_inspection
    new_target=bool(s.summary) and not same_target(context.scene,rig,s.source)
    if new_target:lines(layout,context,"対象が変わりました。表示は前回の記録です")
    if s.summary and not new_target:
        layout.prop(s,"expanded",text="設定と再検査",icon="TRIA_DOWN" if s.expanded else "TRIA_RIGHT",emboss=False)
    if new_target or not s.summary or s.expanded:draw_config(layout,context)
    results(layout,context)
    box=layout.box()
    box.label(text="元の作品を残して試す",icon="DUPLICATE")
    if opt.part=="BODY" and opt.scope=="ALL" and (not cfg.leg_rest_axes or cfg.leg_profile):
        box.prop(opt,"fix")
        if opt.fix=="AUTO":
            box.prop(cfg,"fit_body")
            if cfg.fit_body:box.label(text="補正は指定した支持足の滑りのみ")
            else:box.prop(cfg,"bake")
        else:lines(box,context,"FKの単独の曲げ戻しが対象")
        if cfg.elbow_reference:lines(box,context,"肘の参照設定あり")
        if opt.grip or opt.held:lines(box,context,"再生範囲の全体で保持を検査")
        row=box.row()
        row.enabled=bool(not new_target and rig and rig.animation_data and rig.animation_data.action)
        row.operator("hm.motion_run",text="補正を別ファイルで試す").kind="correct"
    else:lines(box,context,"補正には全身・再生範囲を選び脚の骨軸比較をオフにします")
    box.operator("hm.motion_run",text="元の演技を別ファイルに復元").kind="restore"


CLASSES=(Options,Finding,Session,HMGoto,HMReport)
