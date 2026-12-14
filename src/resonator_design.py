"""10 GHz λ/4 CPW共振器(ハンガー型、J字形)の設計とDXF出力。

waveguide_template.dxf(SMPコネクタのフットプリント)の上に、
50 Ω フィードラインと λ/4 共振器を描き足す。

共振器の形(フィードラインの上側に置いた J 字):

    開放端 ─┐
            │ 縦の棒 (L_STEM)          ┌─ GND に短絡
            │                         │ 返し (L_HOOK)
            └─────── 結合区間 (L_COUP) ─┘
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

# =====================================================================
# 設計パラメータ(ここを変えれば寸法が変わる)
# =====================================================================
F0_GHZ = 10.0        # 目標共振周波数 [GHz]
Z_FEED = 50.0        # フィードラインの特性インピーダンス [Ω]
BACK_METAL = True    # 裏面金属あり(学生確認済み)

G_FEED = 0.20        # フィードラインのギャップ [mm]
G_COUP = 0.26        # フィードラインと結合区間のすき間 [mm] ← 外部Qを決める
G_RES = 0.12         # 共振器のギャップ [mm](加工限界)
G_END = 0.20         # 共振器の開放端と GND のすき間 [mm]
L_COUP = 1.0         # 結合区間(J の底、フィードラインと平行)の長さ [mm](仮の値)
L_HOOK = 0.5         # 返し(J の先端、上に曲がって GND に短絡)の長さ [mm](仮の値)
W_RES = None         # 共振器の中心導体幅 [mm]。None なら G_RES で Z_FEED になる幅を計算
RES_X_CENTER = 15.0  # 結合区間の中心の x 座標 [mm]

L_TAPER = 1.0        # コネクタパッド幅からフィードライン幅へのテーパ長 [mm](仮の値)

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

from substrates import DEFAULT as SUB                       # noqa: E402
from txline import (cpw, cpw_width_for, cpw_conductor_alpha,  # noqa: E402
                    dielectric_q, C0)
from cpwcoupling import CoplanarStrips, strip_edges, qext_tline  # noqa: E402

# =====================================================================
# 1. 物理計算(寸法の根拠)
# =====================================================================
f0 = F0_GHZ * 1e9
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
beta = 2 * np.pi * f0 * np.sqrt(ee_rline) / C0
q_cond = beta / (2 * alpha)
q_diel = dielectric_q(er, ee_rline, SUB["tan_delta"])
q_int = 1 / (1 / q_cond + 1 / q_diel)

# 1-3. λ/4 の長さ(中心線で測る)と縦の棒の長さ
L_RES = 0.25 * C0 / (f0 * np.sqrt(ee_rline)) * 1e3
L_STEM = L_RES - L_COUP - L_HOOK

# 1-4. 結合区間の断面: 外側G | G_FEED | フィード | G_COUP | 共振器 | G_RES | 内側G
edges = strip_edges([G_FEED, W_FEED, G_COUP, W_RES, G_RES])
cp = CoplanarStrips(edges, 1.0, er, h_mm=h_back).coupling(feed=0, res=1)

# 1-5. 外部Q: 開放端から L_STEM の位置から L_COUP だけ結合する(短絡端の近く)
q = qext_tline(f0, "quarter", z_rline, ee_rline, L_STEM, L_COUP,
               cp["c_m"], cp["l_m"], cp["z_feed"], cp["eps_eff_feed"])

print(f"基板: {SUB['name']}  εr={er}  h={h} mm  裏面金属={'あり' if BACK_METAL else 'なし'}")
print(f"フィードライン: w = {W_FEED} mm, g = {G_FEED} mm -> Z0 = {z_line:.1f} Ω, εeff = {ee_line:.2f}")
print(f"共振器の線路: w = {W_RES} mm, g = {G_RES} mm -> Z0 = {z_rline:.1f} Ω, εeff = {ee_rline:.2f}")
print(f"共振器長 λ/4 = {L_RES:.3f} mm = 縦の棒 {L_STEM:.3f} + 結合区間 {L_COUP} + 返し {L_HOOK}")
print(f"内部Q: 導体 {q_cond:.0f}, 誘電体 {q_diel:.0f} -> Q_int = {q_int:.0f}")
print(f"結合: c_m = {cp['c_m']*1e12:.1f} fF/mm, l_m = {cp['l_m']*1e9:.1f} nH/m, "
      f"k_C = {cp['k_C']:.3f}, k_L = {cp['k_L']:.3f}")
print(f"外部Q: Q_ext = {q['Q_ext']:.0f}  (容量のみ {q['Q_C']:.0f}, 誘導のみ {q['Q_L']:.0f})")
print(f"Q_ext / Q_int = {q['Q_ext']/q_int:.2f}  (1 で臨界結合)")

# =====================================================================
# 2. 図形の座標(すべて closed polygon)
# =====================================================================
xL, xR = COMSOL_X
yB, yT = COMSOL_Y
xpL, xpR = X_PAD_END                  # パッドの端(ここからテーパ開始)
xtL, xtR = xpL + L_TAPER, xpR - L_TAPER   # テーパの終わり
hp, hw = W_PAD / 2, W_FEED / 2
e = hw + G_FEED                       # フィードライン中心から GND 端まで

# 2-1. フィードライン(パッド幅 -> テーパ -> 50 Ω -> テーパ -> パッド幅)
feed = [(xL, Y_FEED + hp), (xpL, Y_FEED + hp), (xtL, Y_FEED + hw),
        (xtR, Y_FEED + hw), (xpR, Y_FEED + hp), (xR, Y_FEED + hp),
        (xR, Y_FEED - hp), (xpR, Y_FEED - hp), (xtR, Y_FEED - hw),
        (xtL, Y_FEED - hw), (xpL, Y_FEED - hp), (xL, Y_FEED - hp)]

# 2-2. J 字共振器の位置(中心線)。左が縦の棒(上端が開放端)、右が返し(上端で短絡)
hr = W_RES / 2
y_bc = Y_FEED + hw + G_COUP + hr      # 結合区間の中心線の y
x_sc = RES_X_CENTER - L_COUP / 2      # 縦の棒の中心線の x
x_hc = RES_X_CENTER + L_COUP / 2      # 返しの中心線の x
y_open = y_bc + L_STEM                # 開放端の y
y_hook = y_bc + L_HOOK                # 返しが GND につながる y

# 導体の端
xs0, xs1 = x_sc - hr, x_sc + hr       # 縦の棒の左右
xh0, xh1 = x_hc - hr, x_hc + hr       # 返しの左右
yb0, yb1 = y_bc - hr, y_bc + hr       # 結合区間の下上

# 2-3. 上側 GND(共振器と一体。J 字のまわりだけ G_RES の幅でくり抜く)
gnd_top = [(xL, yT), (xR, yT), (xR, Y_FEED + LAUNCH_GND),
           (xpR, Y_FEED + LAUNCH_GND), (xtR, Y_FEED + e),
           (xh1 + G_RES, Y_FEED + e), (xh1 + G_RES, y_hook),   # 返しの右のすき間
           (xh1, y_hook), (xh1, yb0),                         # 返しの右端(上端で GND と接続)
           (xs0, yb0), (xs0, y_open), (xs1, y_open),          # 結合区間の下端 -> 縦の棒
           (xs1, yb1), (xh0, yb1), (xh0, y_hook),             # J の内側
           (xh0 - G_RES, y_hook), (xh0 - G_RES, yb1 + G_RES), # J の内側の GND
           (xs1 + G_RES, yb1 + G_RES), (xs1 + G_RES, y_open + G_END),
           (xs0 - G_RES, y_open + G_END),                     # 開放端のすき間
           (xs0 - G_RES, Y_FEED + e), (xtL, Y_FEED + e),
           (xpL, Y_FEED + LAUNCH_GND), (xL, Y_FEED + LAUNCH_GND)]

# 2-4. 下側 GND
gnd_bot = [(xL, yB), (xL, Y_FEED - LAUNCH_GND), (xpL, Y_FEED - LAUNCH_GND),
           (xtL, Y_FEED - e), (xtR, Y_FEED - e), (xpR, Y_FEED - LAUNCH_GND),
           (xR, Y_FEED - LAUNCH_GND), (xR, yB)]

SHAPES = {"Feedline": feed, "GND_Resonator": gnd_top, "GND_bottom": gnd_bot}

# 加工ルールの確認
for name, val in [("G_FEED", G_FEED), ("G_COUP", G_COUP), ("G_RES", G_RES),
                  ("G_END", G_END), ("W_FEED", W_FEED), ("W_RES", W_RES)]:
    assert val >= 0.12, f"{name} = {val} mm が最小寸法 0.12 mm 未満"
assert L_COUP - W_RES >= 2 * G_RES + 0.12, "L_COUP が短すぎて J の内側に GND が入らない"
assert L_HOOK >= hr + G_RES + 0.12, "L_HOOK が短すぎて J の内側に GND が入らない"
assert L_STEM > L_HOOK, "縦の棒が返しより短い。L_COUP か L_HOOK を短くする"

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
