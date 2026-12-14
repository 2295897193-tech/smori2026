"""10 GHz λ/4 CPW共振器(ハンガー型、L字に丸く曲げた形)の設計とDXF出力。

waveguide_template.dxf(SMPコネクタのフットプリント)の上に、
50 Ω フィードラインと λ/4 共振器を描き足す。

共振器の形(ホワイトボードのスケッチ。フィードラインの上側に置く):

                         ┃ ← 上端: GND に短絡
                         ┃ 縦の腕 (L_STEM)
                         ┃
     開放端 → ━━━━━━━━━━━╯ ← 1/4 円で曲げる (半径 R_BEND)
              横の腕 (L_ARM)、フィードラインと平行に結合
    ══════════════ フィードライン ══════════════

リポジトリのルート(このファイルの1つ上のフォルダ)で実行する:

    python src/resonator_design.py

すべての長さの単位は mm。
"""

from pathlib import Path
import sys

import numpy as np
import ezdxf
from ezdxf import bbox
from shapely.geometry import LineString, Polygon

# =====================================================================
# 設計パラメータ(ここを変えれば寸法が変わる)
# =====================================================================
F0_GHZ = 10.0        # 目標共振周波数 [GHz]
Z_FEED = 50.0        # フィードラインの特性インピーダンス [Ω]
BACK_METAL = True    # 裏面金属あり(学生確認済み)

G_FEED = 0.20        # フィードラインのギャップ [mm]
G_COUP = 0.12        # フィードラインと横の腕のすき間 [mm](加工限界)
G_RES = 0.12         # 共振器のギャップ [mm](加工限界)
G_END = 0.20         # 共振器の開放端と GND のすき間 [mm]
W_RES = None         # 共振器の中心導体幅 [mm]。None なら G_RES で Z_FEED になる幅を計算
L_ARM = None         # 横の腕の長さ [mm] ← 外部Qを決める。None なら臨界結合になる長さを計算
R_BEND = 0.5         # 曲がりの 1/4 円の半径(中心線)[mm]
RES_X_CENTER = 15.0  # 共振器(開放端から縦の腕まで)の中心の x 座標 [mm]

L_TAPER = 1.0        # コネクタパッド幅からフィードライン幅へのテーパ長 [mm](仮の値)
N_ARC = 48           # 半円を折れ線で近似するときの分割数(1/4 円はその半分)

# --- テンプレートから読み取った値 ---
TEMPLATE = "waveguide_template.dxf"
COMSOL_X = (6.2, 23.8)    # COMSOL_plane(17.6 mm x 17 mm)の x 範囲
COMSOL_Y = (-17.0, 0.0)   # COMSOL_plane の y 範囲
Y_FEED = -8.5             # フィードライン中心の y 座標(SMPピンの中心)
W_PAD = 0.6               # SMP信号パッドの幅
X_PAD_END = (8.0, 22.0)   # 左右の SMP 信号パッドの内側の端の x 座標
LAUNCH_GND = 1.9          # コネクタ付近の GND 端までの距離(中心から、SMP GNDパッドと同じ)

# --- 出力ファイル ---
OUT_DXF = "output/resonator_design.dxf"
OUT_COMSOL = "output/resonator_design_COMSOL.dxf"
DROP_LAYERS = ["構築線", "補助線"]   # テンプレートの作図用補助線は出力しない

# =====================================================================
# 0. フォルダと計算スクリプトの場所
# =====================================================================
ROOT = Path.cwd() if (Path.cwd() / TEMPLATE).exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / ".claude/skills/microwave-lab/scripts"))

from scipy.optimize import brentq                           # noqa: E402
from substrates import DEFAULT as SUB                       # noqa: E402
from txline import (cpw, cpw_width_for, cpw_conductor_alpha,  # noqa: E402
                    dielectric_q, C0)
from cpwcoupling import CoplanarStrips, strip_edges, qext_from_profile  # noqa: E402

# =====================================================================
# 1. 物理計算(寸法の根拠)
# =====================================================================
f0 = F0_GHZ * 1e9
w0 = 2 * np.pi * f0
er, h = SUB["eps_r"], SUB["h_mm"]
h_back = h if BACK_METAL else None

# 1-1. 50 Ω になる中心導体幅
W_FEED = round(cpw_width_for(Z_FEED, G_FEED, er, h_back, lo=0.01, hi=5.0), 3)
if W_RES is None:
    W_RES = round(cpw_width_for(Z_FEED, G_RES, er, h_back, lo=0.01, hi=5.0), 3)
z_line, ee_line = cpw(W_FEED, G_FEED, er, h_back)
z_rline, ee_rline = cpw(W_RES, G_RES, er, h_back)

# 1-2. 共振器の線路の内部Q(導体損 + 誘電損)
alpha = cpw_conductor_alpha(W_RES * 1e-3, G_RES * 1e-3, SUB["t_cu_mm"] * 1e-3,
                            f0, ee_rline, roughness_factor=1.5)
beta = w0 * np.sqrt(ee_rline) / C0
q_cond = beta / (2 * alpha)
q_diel = dielectric_q(er, ee_rline, SUB["tan_delta"])
q_int = 1 / (1 / q_cond + 1 / q_diel)

# 1-3. λ/4 の長さ(中心線で測る) = 横の腕 + 1/4 円 + 縦の腕
L_RES = 0.25 * C0 / (f0 * np.sqrt(ee_rline)) * 1e3
L_ARC = np.pi * R_BEND / 2


# 1-4. 外部Q: 横の腕と 1/4 円の各点で、フィードラインとのすき間 s から c_m, l_m を
#      等角写像で求め、共振器の電圧・電流分布と合わせて積分する。
#      断面: 外側G | G_FEED | フィード | s | 共振器 | G_RES | 内側G
def coupling_per_length(s):
    cp = CoplanarStrips(strip_edges([G_FEED, W_FEED, s, W_RES, G_RES]),
                        1.0, er, h_mm=h_back).coupling(feed=0, res=1)
    return cp["c_m"], cp["l_m"]


cm_arm, lm_arm = coupling_per_length(G_COUP)                 # 横の腕(すき間一定)
t_arc = np.linspace(-np.pi / 2, 0, 41)[1:]                    # 1/4 円の角度(底 -> 右端)
s_arc = G_COUP + R_BEND * (1 + np.sin(t_arc))                 # 1/4 円の各点のすき間
cl_arc = np.array([coupling_per_length(s) for s in s_arc])


def external_q(l_arm):
    """横の腕の長さ l_arm [mm] のときの (Q_ext, 容量のみ, 誘導のみ)。"""
    x_arm = np.linspace(0, l_arm, 41)                        # 開放端から右へ
    x = np.r_[x_arm, l_arm + R_BEND * np.cos(t_arc)]          # フィードライン方向の位置
    u = np.r_[x_arm, l_arm + R_BEND * (t_arc + np.pi / 2)]    # 開放端から中心線に沿った距離
    c_m = np.r_[np.full(len(x_arm), cm_arm), cl_arc[:, 0]]
    l_m = np.r_[np.full(len(x_arm), lm_arm), cl_arc[:, 1]]
    v = np.cos(beta * u * 1e-3)                               # 電圧(開放端で 1 V)
    i = -1j * np.sin(beta * u * 1e-3) / z_rline               # 電流
    energy = np.pi / (8 * w0 * z_rline)                       # λ/4 共振器の蓄積エネルギー
    return qext_from_profile(f0, x, v, i, energy, c_m, l_m, z_line, ee_line)


if L_ARM is None:   # Q_ext = Q_int(臨界結合)になる横の腕の長さを探す
    L_ARM = round(brentq(lambda la: external_q(la)[0] - q_int, 0.05, L_RES - L_ARC - 0.3), 3)
L_STEM = L_RES - L_ARM - L_ARC
q_ext, q_c, q_l = external_q(L_ARM)

print(f"基板: {SUB['name']}  εr={er}  h={h} mm  裏面金属={'あり' if BACK_METAL else 'なし'}")
print(f"フィードライン: w = {W_FEED} mm, g = {G_FEED} mm -> Z0 = {z_line:.1f} Ω, εeff = {ee_line:.2f}")
print(f"共振器の線路: w = {W_RES} mm, g = {G_RES} mm -> Z0 = {z_rline:.1f} Ω, εeff = {ee_rline:.2f}")
print(f"共振器長 λ/4 = {L_RES:.3f} mm = 横の腕 {L_ARM} + 1/4 円 {L_ARC:.3f} + 縦の腕 {L_STEM:.3f}")
print(f"内部Q: 導体 {q_cond:.0f}, 誘電体 {q_diel:.0f} -> Q_int = {q_int:.0f}")
print(f"横の腕の結合: c_m = {cm_arm*1e12:.1f} fF/mm, l_m = {lm_arm*1e9:.1f} nH/m")
print(f"外部Q: Q_ext = {q_ext:.0f}  (容量のみ {q_c:.0f}, 誘導のみ {q_l:.0f})")
print(f"Q_ext / Q_int = {q_ext/q_int:.2f}  (1 で臨界結合)")

# =====================================================================
# 2. 図形の座標(すべて closed polygon)
# =====================================================================
xL, xR = COMSOL_X
yB, yT = COMSOL_Y
xpL, xpR = X_PAD_END                      # パッドの端(ここからテーパ開始)
xtL, xtR = xpL + L_TAPER, xpR - L_TAPER   # テーパの終わり
hp, hw = W_PAD / 2, W_FEED / 2
e = hw + G_FEED                           # フィードライン中心から GND 端まで

# 2-1. フィードライン(パッド幅 -> テーパ -> 50 Ω -> テーパ -> パッド幅)
feed = [(xL, Y_FEED + hp), (xpL, Y_FEED + hp), (xtL, Y_FEED + hw),
        (xtR, Y_FEED + hw), (xpR, Y_FEED + hp), (xR, Y_FEED + hp),
        (xR, Y_FEED - hp), (xpR, Y_FEED - hp), (xtR, Y_FEED - hw),
        (xtL, Y_FEED - hw), (xpL, Y_FEED - hp), (xL, Y_FEED - hp)]

# 2-2. 共振器の中心線: 開放端 -> 横の腕 -> 1/4 円 -> 縦の腕 -> 短絡端
hr = W_RES / 2
y_arm = Y_FEED + hw + G_COUP + hr                 # 横の腕の中心線の y
x_open = RES_X_CENTER - (L_ARM + R_BEND) / 2     # 開放端の x
x_bend = x_open + L_ARM                          # 曲がり始めの x
x_stem = x_bend + R_BEND                         # 縦の腕の中心線の x
y_short = y_arm + R_BEND + L_STEM                # 短絡端の y(ここで GND につながる)

th = np.linspace(-np.pi / 2, 0, N_ARC // 2 + 1)
arc = [(x_bend + R_BEND * np.cos(t), y_arm + R_BEND + R_BEND * np.sin(t)) for t in th]
center_line = [(x_open, y_arm)] + arc + [(x_stem, y_short)]

# 2-3. 共振器の導体(中心線を W_RES/2 太らせる)と、まわりのくり抜き
#      (中心線を W_RES/2 + G_RES 太らせる。開放端側だけ G_END 延ばす)
conductor = LineString(center_line).buffer(hr, cap_style="flat", join_style="mitre")
slot_line = [(x_open - G_END, y_arm)] + center_line
slot = LineString(slot_line).buffer(hr + G_RES, cap_style="flat", join_style="mitre")

# 2-4. 上側 GND(共振器と一体)= GND の領域 - くり抜き + 共振器
gnd_top_base = Polygon([(xL, yT), (xR, yT), (xR, Y_FEED + LAUNCH_GND),
                        (xpR, Y_FEED + LAUNCH_GND), (xtR, Y_FEED + e),
                        (xtL, Y_FEED + e), (xpL, Y_FEED + LAUNCH_GND),
                        (xL, Y_FEED + LAUNCH_GND)])
gnd_top_shape = gnd_top_base.difference(slot).union(conductor)
assert gnd_top_shape.geom_type == "Polygon" and len(gnd_top_shape.interiors) == 0, \
    "上側 GND が1つの穴なし輪郭にならない。寸法を確認する。"
gnd_top = [(round(x, 6), round(y, 6)) for x, y in gnd_top_shape.exterior.coords[:-1]]

# 2-5. 下側 GND
gnd_bot = [(xL, yB), (xL, Y_FEED - LAUNCH_GND), (xpL, Y_FEED - LAUNCH_GND),
           (xtL, Y_FEED - e), (xtR, Y_FEED - e), (xpR, Y_FEED - LAUNCH_GND),
           (xR, Y_FEED - LAUNCH_GND), (xR, yB)]

SHAPES = {"Feedline": feed, "GND_Resonator": gnd_top, "GND_bottom": gnd_bot}

# 加工ルールと形の確認
for name, val in [("G_FEED", G_FEED), ("G_COUP", G_COUP), ("G_RES", G_RES),
                  ("G_END", G_END), ("W_FEED", W_FEED), ("W_RES", W_RES)]:
    assert val >= 0.12, f"{name} = {val} mm が最小寸法 0.12 mm 未満"
assert R_BEND - hr >= G_RES + 0.12, "R_BEND が小さすぎて曲がりの内側に GND が入らない"
assert L_STEM > 0.3, "縦の腕が短すぎる。L_ARM か R_BEND を小さくする"

# =====================================================================
# 3. DXF 出力
# =====================================================================
doc = ezdxf.readfile(ROOT / TEMPLATE)
msp = doc.modelspace()
for ent in list(msp):
    if ent.dxf.layer in DROP_LAYERS:
        msp.delete_entity(ent)

colors = {"Feedline": 1, "GND_Resonator": 5, "GND_bottom": 5}
for name, pts in SHAPES.items():
    if name not in doc.layers:
        doc.layers.add(name, color=colors[name])
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": name})

# 図形全体の左上を CAD 原点 (0, 0) に平行移動
box = bbox.extents(msp)
dx, dy = -box.extmin.x, -box.extmax.y
for ent in msp:
    ent.translate(dx, dy, 0)
print(f"平行移動量: dx = {dx:.3f} mm, dy = {dy:.3f} mm")

(ROOT / "output").mkdir(exist_ok=True)
doc.saveas(ROOT / OUT_DXF)
print(f"書き出し: {OUT_DXF}")

# COMSOL 用: 同じ図形に COMSOL_plane の範囲を矩形として追加
doc.layers.add("COMSOL_boundary", color=3)
msp.add_lwpolyline([(xL + dx, yB + dy), (xR + dx, yB + dy),
                    (xR + dx, yT + dy), (xL + dx, yT + dy)],
                   close=True, dxfattribs={"layer": "COMSOL_boundary"})
doc.saveas(ROOT / OUT_COMSOL)
print(f"書き出し: {OUT_COMSOL}")
