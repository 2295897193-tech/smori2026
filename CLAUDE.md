# Microwave Resonator Design Course

このrepositoryは学部実験用のマイクロ波共振器設計環境である。

## General rules

学生とは日本語で会話する。

学生がPythonを知らないことを前提に、
コード変更を行う前に何をするか簡潔に説明する。

DXF生成にはPythonとezdxfを使用する。
ただし、コードと出力の関係がわかりやすいように、pythonコードおよび、これと全く同じものをjupytar notebook形式で生成する。

すべての長さの単位はmmとする。

## Skills

スキルは基本的に下記を使用する。
- `microwave-lab` — 物理量の計算(伝送線路、容量、Q、結合)と測定制御クラスの作成。
  寸法の根拠を出すとき、測定コードを書くときはこちら。

`microwave-lab` の計算スクリプトは
`.claude/skills/microwave-lab/scripts/` にあり、リポジトリのどこからでも
パスを指定して実行できる。設計値の妥当性を確認するときは、記憶や概算ではなく
これらを実行して数値を出す。

## 規定の基板

基板は特に指定がない限り Rogers RO3210 とする。

- 設計用比誘電率 εr = 10.8
- 基板厚 0.7 mm
- 銅厚 18 µm
- tanδ = 0.0027

値は `.claude/skills/microwave-lab/scripts/substrates.py` の `DEFAULT` から import して使い、
コードに直接打ち込まない。裏面金属の有無は基板データではなく設計ごとに学生に確認する。

## 結合・容量の計算（等角写像）

フィードラインと共振器の結合、および共振器内部の容量は、共振器の種類によらず
`.claude/skills/microwave-lab/scripts/cpwcoupling.py` の等角写像（conformal map）で計算する。
使い方の例は `.claude/skills/microwave-lab/examples/cpw_coupling_example.ipynb` にある。

対象とする共振器の例:
- 分布定数 λ/4・λ/2 CPW共振器（フィードラインと平行な結合区間）
- 集中定数LC共振器（インダクタ線やキャパシタのパッドがフィードラインと平行に走る区間、
  インダクタ線とIDCの容量、IDCの指間容量）
- ステップインピーダンス共振器、リング共振器などの結合部

手順:
1. 結合区間（または容量を担う区間）の断面を
   「外側G | gap | 導体 | gap | ... | gap | 外側G」の並びとして書き出し、
   `strip_edges` または `pair_edges` で導体端を作る（寸法は mm）。
2. `CoplanarStrips(...)` で容量行列を計算し、`coupling()` で
   **容量結合（c_m）と誘導結合（l_m）の両方**を求める。容量だけで結合を評価しない。
3. 外部Qは共振器の種類に応じて `qext_tline`（λ/4・λ/2）、`qext_lumped`（集中定数LC）、
   `qext_from_profile`（その他、電圧・電流分布を与える）で計算し、
   容量のみ・誘導のみの値も学生に示す。
4. 裏面グラウンドの有無と基板厚 `h_mm` は結果を大きく変えるので、推測せず学生に確認する。
5. 断面全幅が基板厚の約15倍を越える場合、導体が一直線に並ばない場合（多層・ブロードサイド）、
   金属厚が無視できない場合は等角写像の前提外であることを説明し、`fdcap.py` で計算するか、
   電磁界シミュレーションでの確認が必要であることを述べる。



## Files

DXFの最終出力は
output/resonator_design.dxf

とする。
ただし、図形の左上をCAD原点に平行移動すること。
templateファイルが仮に与えられていてCOMSOL_planeが指定されている場合には、その範囲そのものを図形全体を囲む矩形として追加すること。
ない場合には図形の外形を囲む矩形を描くこと。
この出力を
output/resonator_design_COMSOL.dxf
とする。

ハッチングはどの図形に対しても行わず、すべて輪郭線（closed polyline）のみとする。

previewは

output/resonator_preview.png

とする。

## Validation

DXFを変更した場合には必ず

python src/validate_dxf.py

を実行する。

さらに

python src/preview_dxf.py

を実行してPNG previewを生成する。
また同じpreview表示コードをdxf生成pythonファイル作成時に作成したjupytar notebookに新しいセルを追加して加え、
png形式でjupytar notebook上で表示できるようにする。

## Fabrication rules

minimum linewidth = 0.12 mm

minimum gap = 0.12 mm

加工用輪郭はclosed polygonとする。

## Design process

必要な物理パラメータを学生に確認する。
これ以外に不明な寸法および要件を勝手に推測して確定しない。

設計変更を行う際には、

1. 変更するパラメータ
2. 変更理由
3. 予想される物理的効果

を学生に説明する。

## Code

設計パラメータはPythonファイル冒頭にまとめる。

コードを必要以上に複雑にしない。

学生が後から寸法を容易に変更できるようにする。
