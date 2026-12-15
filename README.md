# Human Motion Studio　｜　Blenderの人体動作チェック

**無料・公開ベータ版　v1.0.0-beta.1**　[練習セットをダウンロード](https://github.com/demorio-ai/blender-human-motion/releases/download/v1.0.0-beta.1/Blender-Motion-Check-1.0.0-beta.1.zip) ・ [配布ファイル一覧](https://github.com/demorio-ai/blender-human-motion/releases/tag/v1.0.0-beta.1) ・ [不具合や改善点を送る](https://github.com/demorio-ai/blender-human-motion/issues/new/choose)

**64コマ目と65コマ目では握れているのに、その間だけペンが滑る。** そんなときに、見直したい時刻と部位を探すツールです。指と小物のずれ、足滑り、手首の曲げ過ぎなどを検査し、対応する問題では補正候補を別ファイルで比較できます。

![練習用のペンを5時点で検査。64.5コマ目に右手の3本の指で約6 mmのずれを検出](demo/pen.png)

練習用の `slip.blend` に意図的に入れたずれです。画像は練習ファイルの手元と実測値を使った解説図です。Blender 単体で練習でき、アドオンの実行に API キー、追加の Python、作品のアップロードは不要です。Windows の Blender 4.5.17 LTS と 5.1.2 で確認しています。

## 使い方を選ぶ

### Codex で使う

作業プロジェクトのフォルダーで次を実行します。インストール先に既存の同名スキルがある場合は、先にバックアップしてください。

~~~sh
npx skills add demorio-ai/blender-human-motion -a codex
~~~

同じスキルを他の対応エージェントにも追加する場合は `npx skills add demorio-ai/blender-human-motion` で対象を選べます。導入には Node.js とネット接続が必要です。確認環境は Node.js 24、skills 1.11.0。[CLI の利用統計と停止方法](https://github.com/vercel-labs/skills#telemetry)も確認できます。下の ZIP でも同じスキルを導入できます。

プロジェクトを Codex で開き直し、作品のコピーと Blender の場所を指定して試します。Codex 自体の利用環境は別途必要です。

> $blender-human-motion で、この作品の右手首を検査して。気になるコマと理由を HTML で見せて。補正はしないで。

[スキルの説明とコマンド例](skills/blender-human-motion/SKILL.md) ・ [持ち物と指の設定](skills/blender-human-motion/references/物を握る.md)

### ZIP で使う

下のどれか1つを選んでください。GitHub の「Code → Download ZIP」や「Source code」はリポジトリ一式です。Blender の「ディスクからインストール」にはアドオン専用 ZIP を指定します。

| 使いたいもの | 選ぶ ZIP |
| --- | --- |
| 初めて試す | [練習ファイルとアドオンをまとめて入手](https://github.com/demorio-ai/blender-human-motion/releases/download/v1.0.0-beta.1/Blender-Motion-Check-1.0.0-beta.1.zip) |
| Blender に直接入れる | [アドオンのみ](https://github.com/demorio-ai/blender-human-motion/releases/download/v1.0.0-beta.1/blender-human-motion-addon-1.0.0-beta.1.zip) |
| Codex に手動で入れる | [スキルのみ](https://github.com/demorio-ai/blender-human-motion/releases/download/v1.0.0-beta.1/blender-human-motion-skill-1.0.0-beta.1.zip) |

アドオン単体は展開せず「ディスクからインストール」に指定します。スキル ZIP は作業プロジェクトの `.agents/skills/` に展開し、`.agents/skills/blender-human-motion/SKILL.md` があることを確認してください。

## 練習用のペンを調べる

1. 練習用 ZIP を展開します。Blender の「編集 → プリファレンス → アドオン」のメニューで「ディスクからインストール」を選び、**中に入っている addon の ZIP** を指定します。Human Motion Studio を有効にします。
2. 練習フォルダーの **slip.blend** を開き、3D ビューで N キー →「人体動作」を開きます。書き込める保存先を指定します。検査範囲は「再生範囲」、検査対象は「全身」にします。
3. 「指と物の距離・ずれを調べる」をオンにして Pen と右手を選択。親指・人差し指・中指を選び、距離とずれの上限をどちらも 2 mm にして「今の作品を検査」を押します。
4. ペンに触れたまま、指の接点がずれるのを3本で検出します。**steady.blend** を同じ条件で試すと、3本とも範囲内です。「骨格と検査結果を見る」で確認できます。練習フォルダーには結果の HTML も入っています。

結果を先に見たい場合は、練習フォルダーの `slip.html` と `steady.html` をブラウザーで開けます。片方だけでずれが検出されることを確認するための2つの例です。

## 自分の作品で使う

作品を保存した Blender と同じ版か、それ以降で作品のコピーを開き、調べたい人物のアーマチュアかスキンを選びます。書き込める保存先を設定し、最初は「今のポーズ」か短い「プレビュー範囲」で試してください。既存のアニメーションは、ライブラリにない動作も検査できます。

- 人物が複数いる場合は対象を選びます。骨の左右や親子関係を確定できないときは対応表と初期姿勢を確認します。
- 「未測定」「必須不足」は判断材料が足りない項目です。特に体重移動で腕の交差だけを直せても、重心は測定できないことがあります。
- 検査後にキーや再生範囲を編集したら再検査します。元のキーや骨格が変わって復元を止めた場合は、手元の原本からやり直します。
- 補正を試すときは元ファイルを残して新しい名前で保存し、同じ区間を再生して比べてください。意図した演技、接地、別の部位の変化を確かめてから採用します。
- 骨のない人物への自動リグや体格ごとの生成には条件があります。特殊な骨格・衣装・極端な頭身では保留や誤検出があり、すべての動作を生成・補正できるわけではありません。演技の自然さは目でも確認してください。

## 動作確認した範囲

過去の検証に使った外部モーション96本のうち、25本は指摘を減らした補正候補が作れました。70本は改善を確認できず元の動作を保持し、1本は当初から指摘なしでした。補正候補を作れた25本は2種類のリグに集中し、すべての候補に指摘が残りました。この結果を初見の作品への成功率や、見た目の自然さの評価には使えません。

別の試験で、外部の5体に16種類ずつ動作を付けました。80件のうち43件は測定範囲内で指摘なし、12件はメッシュの伸び縮みなどの指摘あり、9件は測定不足、16件は生成を保留しました。1体では全16件が測定不足または保留でした。

複数の持ち物がある場合は、どれを使うか決めて、作品のコピーで小物の表示と関連付けを確認してください。鎖骨や指、眼球の骨が必要な動作では、骨の対応が欠けていると生成を止めます。髪や服の変形は、指摘されたコマの前後を目でも確認してください。

## 改善点を教えてください

**「右足が滑っているのに指摘されなかった」「この画面で迷った」など、ひと言から歓迎します。** 同じ話題は既存の Issue にコメントし、新しい話題は Issues → New issue からお願いします。

[改善点の伝え方](FEEDBACK.md)をご覧ください。作品やログの提出は不要です。公開したくない相談は、X の告知で DM の受付を案内している場合に限り、内容を伏せてご連絡ください。

## コードと素材

コード・独自データは [GPL-3.0-or-later](LICENSE.txt) です。第三者のモデル・モーションとその加工物には素材ごとの条件があります。再利用前に [素材別の出典と利用条件](skills/blender-human-motion/assets/NOTICE.md) をご覧ください。解説図の手には Microsoft Rocketbox の加工モデルを使用しています。[MIT 表記](skills/blender-human-motion/assets/Rocketbox-LICENSE.txt)

アドオンとスキルには、このリポジトリの [Python ソースとデータ](skills/blender-human-motion) を収録しています。[SHA256SUMS.txt](https://github.com/demorio-ai/blender-human-motion/releases/download/v1.0.0-beta.1/SHA256SUMS.txt) で各 ZIP の照合ができます。
