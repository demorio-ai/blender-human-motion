# 同梱素材とライセンス

| 素材 | 出典・加工 |
| --- | --- |
| female-clothed.blend | Microsoft Rocketbox の Female_Adult_01 の身体・骨格・服・靴を使用。頭部を無地の造形に替え、襟元に不透明なインナーを加えた。服と手の画像1枚を埋め込み、MIT表記をファイル内のテキストにも収録した。[固定版の素材](https://github.com/microsoft/Microsoft-Rocketbox/tree/0943055db6ec570bcef9f2c8b41c9e5467c808f9/Assets/Avatars/Adults/Female_Adult_01)・[MITライセンス全文](Rocketbox-LICENSE.txt) |
| male-clothed.blend | スウェットとジーンズは Digital Reality Lab「HSRD-100」HSR0040-Body-037 の着衣表面と写真から作成。襟と裾を切り出し、元の頭・髪・手・靴・持ち物を除き、服をQuaterniusの骨格に合わせてウェイトを作成した。手と靴はMicrosoft RocketboxのMale_Adult_02、無地の頭部は独自造形。画像と作者表示をモデルに埋め込んだ。[スキャンの作者表示・加工内容](HSRD-NOTICE.txt)・[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)・[Rocketbox固定版](https://github.com/microsoft/Microsoft-Rocketbox/tree/0943055db6ec570bcef9f2c8b41c9e5467c808f9/Assets/Avatars/Adults/Male_Adult_02)・[MIT全文](Rocketbox-LICENSE.txt)・[骨格のCC0表示](https://quaternius.com/packs/universalbasecharacters) |
| motions/measured-gestures.json | CMU Graphics Lab の79_06と07_01から、肩を基準とした肘・手首の系列と体幹の角度を抽出、平滑化、正規化した。CMUの原条件を継承する。製品に含めて利用できる。変換品を含むモーションデータ自体の販売は原条件で禁止されている。データベースは NSF EIA-0196217 の助成を受けた。[CMU Motion Capture Database](https://mocap.cs.cmu.edu/)・[使用したFBXの出典・利用条件](https://huggingface.co/datasets/gbionics/cmu-fbx/blob/d18e9d3d14c08318eaa6c0602a6ead7fac40e58c/README.md) |
| motions/*.json.gz | Quaternius, Universal Animation Library 1 Standard, Root Motion版。Idle_Loop、Walk_Loop、Jog_Fwd_Loop、Sitting_Enter、Sitting_Exit、Idle_Talking_Loop の6クリップをBlenderで評価し、身体座標の回転と正規化した骨盤軌道へ変換。入力GLBのSHA-256は be684571ed655a1b892c2c07e6e2aeca053b606c442d34004adaf1d944090d01。[作者によるCC0表示](https://quaternius.com/packs/universalanimationlibrary.html)、[配布ファイルと照合値](https://github.com/WaviestSun/atelier-packs) |

男性の骨格に使った元GLBのSHA-256は d6f3b64cab629f6ddca9ba063811aeffd3663a8a4e49ade47cd9505dc2bbd70f。

白い人形の `white-male-base.blend` と `white-female-base.blend` は上記の男性型と女性型の骨格を使用。手指とそのウェイトは Microsoft Rocketbox の Male_Adult_02、Female_Adult_01 を加工し、袖と画像を除いた。男性型の左右の小指は関節からの距離に合わせて3節間のウェイトを再配分した。[MIT全文](Rocketbox-LICENSE.txt)。頭・胴・腕・脚・足の白い部品は本プロジェクトの造形。着衣スキャンの衣服・写真は含まない。

`motions/offer-timing.json` は上記 CMU Graphics Lab 79_06 の準備・戻りの相対進行と待機時の骨盤変位を抽出したもの。上記 measured-gestures.json と同じ出典・利用条件・謝辞が適用される。

同梱コードと独自資料はGPL-3.0-or-later。第三者の素材と派生データは各行の条件に従う。HSRD-100の断面・立位ランドマークも同データセットのクレジット対象。ANSUR IIの個人別記録は配布物に含めていない。[GPL-3.0-or-later](../LICENSE.txt)
