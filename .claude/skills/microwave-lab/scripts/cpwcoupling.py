"""等角写像(conformal map)によるコプレーナ導体群の容量・誘導結合と外部Q。

フィードラインと共振器の結合を計算するための計算器。断面(伝送方向に垂直な面)で
厚さゼロの導体が一直線に並ぶ構造を扱う:

    外側G | gap | 導体1 | gap | 導体2 | gap | ... | 導体M | gap | 外側G

両端の外側グラウンドは半無限で0 V。導体1..Mは信号線でも内側グラウンドでもよい。
CPWのフィードライン、共振器のCPW、集中定数共振器のインダクタ線やIDCの指など、
どの共振器タイプでも「平行に走る区間」の断面はこの形に帰着する。

計算するもの
  - 容量行列 C' [F/m]               (等角写像、Schwarz-Christoffel型の多項式解)
  - インダクタンス行列 L' [H/m]      (準TEM: L' = mu0*eps0*inv(C'_真空))
  - 結合係数 k_C, k_L と相互量 c_m = -C'_FR, l_m = L'_FR
  - 容量結合と誘導結合を両方含む外部Q   (定在波分布からフィードラインへの放射電力)

基板モデル
  h_mm=None : 上下とも半無限の誘電体。導体が界面上にあるので厳密解。
              基板厚が断面の全幅より十分厚く、裏面金属がないときに使う。
  h_mm=h    : 深さ h に裏面グラウンドがある(導体裏打ち)。下側領域を
              tanh(pi*x/2h) で半平面に写す部分容量法。txline.cpw(h=...) と同じ近似で、
              単独CPWでは一致する。誤差は通常数%。

モデルが言っていないこと: 金属厚、有限な横方向グラウンド幅、ビア、曲がり・端部・
T字の不連続、放射。結合区間の端部効果はとくに短い区間で効くので、最終値は
電磁界シミュレーションで確認すること。

単位: 幾何寸法の入力はすべて mm(引数名の _mm)。単位長さあたりの量は SI
(F/m, H/m)。1 pF/m = 1 fF/mm。

自己テスト:  python cpwcoupling.py
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from substrates import DEFAULT as SUBSTRATE   # 規定の基板 (RO3210)

C0 = 2.99792458e8
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C0 ** 2)


# ----------------------------------------------------------------- geometry
def strip_edges(widths_mm):
    """左から [gap, 導体, gap, 導体, ..., gap] の幅 [mm] を導体端の座標 [mm] に変換する。

    要素数は奇数(gap が導体より1つ多い)。左端の外側グラウンドの端を 0 とする。
    """
    w = np.asarray(widths_mm, dtype=float)
    if w.ndim != 1 or len(w) < 3 or len(w) % 2 == 0:
        raise ValueError("widths_mm は [gap, 導体, gap, ..., gap] の奇数個にする。")
    if np.any(w <= 0) or not np.all(np.isfinite(w)):
        raise ValueError("幅はすべて正の有限値にする。")
    return np.concatenate([[0.0], np.cumsum(w)])


def pair_edges(wf, wr, sfo, sfi, sri, sro, wg):
    """フィードラインF・中央グラウンドGm・共振器Rの断面 [mm] の導体端8点。

    左から  外側G | sfo | F(wf) | sfi | Gm(wg) | sri | R(wr) | sro | 外側G 。
    導体の順序は [F, Gm, R] になる。
    """
    return strip_edges([sfo, wf, sfi, wg, sri, wr, sro])


# ----------------------------------------------------------------- solver
def _half_plane_matrix(edges):
    """上半平面(真空・誘電率 eps0)の無次元容量行列 K。

    実軸上の導体端 x0<...<x_{2M+1}。ギャップは磁気壁(界面に垂直な電界=0)、
    導体は電位一定。複素電位 F=phi+i*psi について

        dF/dz = i * P(z) / sqrt(prod_k (z - x_k)),   P は M-1 次の多項式

    とおくと、ギャップ上で dF/dz は実数、導体上で純虚数になり境界条件を自動的に満たす。
    M 個の係数を「各ギャップの電位差 = 両側の導体の電位差」から決める。導体上の電荷は
    psi の変化量 [eps0 * 1 V あたり] で与えられる。
    戻り値 K に eps0*eps_r を掛けたものが、その誘電体側の容量 [F/m]。
    """
    x = np.asarray(edges, dtype=float)
    m = (len(x) - 2) // 2
    if len(x) < 4 or len(x) % 2 or np.any(np.diff(x) <= 0):
        raise ValueError("導体端は 2M+2 個(M>=1)、単調増加にする。")
    z = (x - 0.5 * (x[0] + x[-1])) / (0.5 * (x[-1] - x[0]))  # 平行移動と拡大は容量を変えない

    def integrals(a, b):
        # 区間 [z_a, z_b] での int t^n / sqrt|D(t)| dt  (n = 0..M-1)。
        # 端点の 1/sqrt 特異性は quad の重み (t-a)^-1/2 (b-t)^-1/2 で厳密に扱う。
        others = np.delete(z, [a, b])
        out = np.empty(m)
        for n in range(m):
            out[n] = quad(lambda t: t ** n / np.sqrt(abs(np.prod(t - others))),
                          z[a], z[b], weight="alg", wvar=(-0.5, -0.5),
                          limit=200, epsabs=1e-13, epsrel=1e-10)[0]
        return out

    # ギャップ j は端点 (2j, 2j+1)、j=0..M。sqrt(D) の分枝から符号 (-1)^(j-M) が出る。
    gaps = [(-1) ** (j - m) * integrals(2 * j, 2 * j + 1) for j in range(m + 1)]
    # 導体 j は端点 (2j-1, 2j)、j=1..M。符号は (-1)^(M+1-j)。
    conds = np.array([(-1) ** (m + 1 - j) * integrals(2 * j - 1, 2 * j)
                      for j in range(1, m + 1)])

    g = np.array(gaps[:m])
    # 電位差: gap0 = V1 - 0, gap j = V_{j+1} - V_j
    t = np.eye(m) - np.eye(m, k=-1)
    scale = np.max(np.abs(g), axis=0)        # 列の規格化で条件数を下げる
    a = np.linalg.solve(g / scale, t) / scale[:, None]
    k = conds @ a
    # 最後のギャップは方程式に使っていない。電位差 = 0 - V_M が成り立つか検算する。
    residual = np.max(np.abs(gaps[m] @ a + np.eye(m)[-1]))
    if residual > 1e-7:
        raise ArithmeticError(f"等角写像の解が不正確(残差 {residual:.1e})。寸法比を確認する。")
    return 0.5 * (k + k.T)


class CoplanarStrips:
    """厚さゼロのコプレーナ導体群。

    edges_mm      : 導体端の座標 [mm](strip_edges, pair_edges で作る)
    eps_r_top     : 上側の比誘電率(空気なら1)
    eps_r_bottom  : 基板の比誘電率(既定は substrates.DEFAULT)
    h_mm          : 裏面グラウンドまでの基板厚 [mm]。None なら裏面金属なし・半無限基板
    """

    def __init__(self, edges_mm, eps_r_top=1.0, eps_r_bottom=SUBSTRATE["eps_r"],
                 h_mm=None):
        self.edges_mm = np.asarray(edges_mm, dtype=float)
        self.eps_r_top = float(eps_r_top)
        self.eps_r_bottom = float(eps_r_bottom)
        self.h_mm = None if h_mm is None else float(h_mm)
        self.n = (len(self.edges_mm) - 2) // 2
        self._k_upper = _half_plane_matrix(self.edges_mm)
        if self.h_mm is None:
            self._k_lower = self._k_upper          # 上下が鏡像なので同じ
        else:
            # 帯 -h<y<0 を tanh(pi*z/2h) で半平面へ写す。裏面グラウンドは両端の
            # 外側グラウンドとつながり、同じ形の問題になる。
            half = 0.5 * (self.edges_mm[-1] - self.edges_mm[0])
            if np.pi * half / (2 * self.h_mm) > 12:
                raise ValueError(
                    "断面の全幅が基板厚の約15倍を越えると tanh 写像の精度が落ちる。"
                    "外側ギャップを縮めるか fdcap.py を使う。")
            xc = 0.5 * (self.edges_mm[0] + self.edges_mm[-1])
            self._k_lower = _half_plane_matrix(
                np.tanh(np.pi * (self.edges_mm - xc) / (2 * self.h_mm)))

    def capacitance_matrix(self):
        """Maxwell容量行列 [F/m]。外側グラウンドを基準に、導体1..Mの順。"""
        return EPS0 * (self.eps_r_top * self._k_upper + self.eps_r_bottom * self._k_lower)

    def vacuum_capacitance_matrix(self):
        """誘電体をすべて真空にしたときの容量行列 [F/m]。インダクタンスの計算に使う。"""
        return EPS0 * (self._k_upper + self._k_lower)

    def coupling(self, feed=0, res=None):
        """2本の信号線 feed, res の結合量を辞書で返す。ほかの導体はすべて0 V(接地)。

        インダクタンスは「接地された導体は戻り電流の経路」とみなして、信号線だけの
        真空容量行列を逆行列にして得る。
        """
        res = self.n - 1 if res is None else res
        idx = np.ix_([feed, res], [feed, res])
        c = self.capacitance_matrix()[idx]
        l = MU0 * EPS0 * np.linalg.inv(self.vacuum_capacitance_matrix()[idx])
        c_m, l_m = -c[0, 1], l[0, 1]
        ee = C0 ** 2 * np.diag(l) * np.diag(c)
        return dict(
            C=c, L=l, c_m=c_m, l_m=l_m,
            k_C=c_m / np.sqrt(c[0, 0] * c[1, 1]),
            k_L=l_m / np.sqrt(l[0, 0] * l[1, 1]),
            z_feed=np.sqrt(l[0, 0] / c[0, 0]), z_res=np.sqrt(l[1, 1] / c[1, 1]),
            eps_eff_feed=ee[0], eps_eff_res=ee[1],
        )


# ----------------------------------------------------------------- external Q
def qext_from_profile(f0, x_mm, v_res, i_res, energy, c_m, l_m, z_feed, eps_eff_feed):
    """結合区間に沿った共振器の電圧・電流分布から外部Qを計算する。

    x_mm   : 結合区間の位置 [mm](フィードラインと同じ向き)
    v_res  : その位置の共振器電圧 [V](複素振幅)
    i_res  : その位置の共振器電流 [A](複素振幅、+x向きを正)
    energy : この振幅での共振器の蓄積エネルギー [J]

    共振器はフィードラインに、単位長さあたり並列電流源 j*w*c_m*V と直列電圧源
    -j*w*l_m*I を作る。整合したフィードラインに両方向へ放射される電力 P から
    Q_ext = w*W/P。弱結合(k << 1)の摂動計算で、共振器側の負荷は無視する。
    戻り値は (Q_ext, 容量結合のみのQ, 誘導結合のみのQ)。
    """
    w = 2 * np.pi * f0
    x = np.asarray(x_mm, dtype=float) * 1e-3
    beta = w * np.sqrt(eps_eff_feed) / C0
    s_i = 1j * w * c_m * np.asarray(v_res) * z_feed     # Z*並列電流源 [V/m]
    s_v = -1j * w * l_m * np.asarray(i_res)             # 直列電圧源 [V/m]

    def q_of(sv, si):
        fwd = np.trapezoid((sv + si) / 2 * np.exp(1j * beta * x), x)
        bwd = np.trapezoid((sv - si) / 2 * np.exp(-1j * beta * x), x)
        p = (abs(fwd) ** 2 + abs(bwd) ** 2) / (2 * z_feed)
        return w * energy / p if p > 0 else np.inf

    return q_of(s_v, s_i), q_of(0 * s_v, s_i), q_of(s_v, 0 * s_i)


def qext_tline(f0, kind, z_res, eps_eff_res, start_mm, length_mm,
               c_m, l_m, z_feed, eps_eff_feed, n=801):
    """分布定数共振器の外部Q(容量結合+誘導結合)。

    kind      : "quarter"(x=0 が開放端、λ/4 が短絡端)または "half"(両端開放、基本モード)
    start_mm  : 開放端から結合区間の始まりまでの距離 [mm]
    length_mm : 結合区間の長さ [mm]
    開放端の近くでは電圧が大きく容量結合が、短絡端の近くでは電流が大きく誘導結合が
    支配的になる。結果は辞書: Q_ext, Q_C(容量のみ), Q_L(誘導のみ), 共振器長。
    """
    w = 2 * np.pi * f0
    beta = w * np.sqrt(eps_eff_res) / C0
    frac = {"quarter": 0.25, "half": 0.5}[kind]
    ell_mm = frac * C0 / (f0 * np.sqrt(eps_eff_res)) * 1e3
    if start_mm < 0 or start_mm + length_mm > ell_mm * (1 + 1e-9):
        raise ValueError(f"結合区間が共振器(長さ {ell_mm:.3f} mm)からはみ出している。")
    x_mm = np.linspace(start_mm, start_mm + length_mm, n)
    v = np.cos(beta * x_mm * 1e-3)                       # V0 = 1 V
    i = -1j * np.sin(beta * x_mm * 1e-3) / z_res         # 電信方程式から
    energy = np.pi / (8 * w * z_res) * (frac / 0.25)     # C'*ell*V0^2/4
    q, qc, ql = qext_from_profile(f0, x_mm, v, i, energy, c_m, l_m, z_feed, eps_eff_feed)
    return dict(Q_ext=q, Q_C=qc, Q_L=ql, resonator_length_mm=ell_mm)


def qext_lumped(f0, c_res, length_mm, c_m, l_m, z_feed, eps_eff_feed,
                v_frac=1.0, i_frac=0.0, n=201):
    """集中定数LC共振器の外部Q(容量結合+誘導結合)。

    c_res     : 共振器の全容量 [F](蓄積エネルギー W = c_res*V0^2/2)
    length_mm : フィードラインと平行に走る区間の長さ [mm]
    v_frac    : その区間の電圧 / キャパシタ電圧 V0。数値か (始点, 終点) の組
                (キャパシタのパッドなら 1、片端接地のインダクタ線なら (0, 1) など)
    i_frac    : その区間の電流 / インダクタ電流 I0 = w*c_res*V0
                (インダクタ線なら 1、キャパシタのパッドなら 0)
    """
    w = 2 * np.pi * f0
    x_mm = np.linspace(0.0, length_mm, n)
    vf = np.broadcast_to(np.asarray(v_frac, dtype=float), (2,))
    v = np.interp(x_mm, [0.0, length_mm], vf)
    i = -1j * w * c_res * i_frac * np.ones_like(x_mm)    # インダクタ電流は電圧から90°遅れる
    energy = 0.5 * c_res
    q, qc, ql = qext_from_profile(f0, x_mm, v, i, energy, c_m, l_m, z_feed, eps_eff_feed)
    return dict(Q_ext=q, Q_C=qc, Q_L=ql)


# ----------------------------------------------------------------- inverse design
def design_dimension(geometry_mm, key, target_cm, bounds_mm, edges=pair_edges,
                     feed=0, res=None, **model_kw):
    """断面の寸法 geometry_mm[key] だけを動かし、c_m = target_cm [F/m] となる値を返す。

    ほかの寸法は固定。bounds_mm の両端で目標を挟めないときは、両端の値を示して止まる。
    model_kw は CoplanarStrips に渡す(eps_r_top, eps_r_bottom, h_mm)。
    """
    def cm_at(v):
        g = {**geometry_mm, key: float(v)}
        return CoplanarStrips(edges(**g), **model_kw).coupling(feed, res)["c_m"]

    lo, hi = bounds_mm
    f_lo, f_hi = cm_at(lo) / target_cm - 1, cm_at(hi) / target_cm - 1
    if f_lo * f_hi > 0:
        raise ValueError(
            f"{key} = {lo} mm で c_m = {cm_at(lo)*1e12:.4g} pF/m、"
            f"{hi} mm で {cm_at(hi)*1e12:.4g} pF/m。目標 {target_cm*1e12:.4g} pF/m を挟めない。")
    return brentq(lambda v: cm_at(v) / target_cm - 1, lo, hi, xtol=1e-7)


def length_for_qext(target_q, bounds_mm, qext_func, **kw):
    """結合長だけを動かして Q_ext = target_q となる長さ [mm] を返す。

    qext_func は qext_tline か qext_lumped。kw にはその length_mm 以外の引数を渡す。
    結合長が λ/4 に近づくと Q_ext は単調でなくなるので、狭い範囲を指定すること。
    """
    def g(length):
        return np.log(qext_func(length_mm=length, **kw)["Q_ext"] / target_q)

    lo, hi = bounds_mm
    if g(lo) * g(hi) > 0:
        raise ValueError("指定した結合長の範囲で目標 Q_ext を挟めない。範囲を見直す。")
    return brentq(g, lo, hi, xtol=1e-7)


# ----------------------------------------------------------------- self test
def verify():
    """解析解・相反性・不変性・極限との一致を確かめる。失敗すれば AssertionError。"""
    from scipy.special import ellipk

    def kk(k):
        return ellipk(k ** 2) / ellipk(1 - k ** 2)

    out = {}
    # 1. 単独CPW(半無限基板): C = 2*eps0*(1+er)*K(k)/K(k')
    w, s, er = 0.3, 0.15, 10.2
    m = CoplanarStrips(strip_edges([s, w, s]), 1.0, er)
    exact = 2 * EPS0 * (1 + er) * kk(w / (w + 2 * s))
    out["cpw_rel_err"] = abs(m.capacitance_matrix()[0, 0] / exact - 1)
    # 2. 導体裏打ちCPW: txline.cpw(h=...) と同じ k3 = tanh(pi*a/2h)/tanh(pi*b/2h)
    h = 0.7
    a, b = w / 2, w / 2 + s
    mb = CoplanarStrips(strip_edges([s, w, s]), 1.0, er, h_mm=h)
    k3 = np.tanh(np.pi * a / (2 * h)) / np.tanh(np.pi * b / (2 * h))
    exact_b = 2 * EPS0 * (kk(a / b) + er * kk(k3))
    out["cbcpw_rel_err"] = abs(mb.capacitance_matrix()[0, 0] / exact_b - 1)
    # 3. 非対称ペア: 相反性、正定値性、平行移動と拡大の不変性
    e = pair_edges(0.017, 0.029, 0.008, 0.011, 0.013, 0.007, 0.023)
    c1 = CoplanarStrips(e, 1.0, er).capacitance_matrix()
    c2 = CoplanarStrips(3.7 * e + 1.3, 1.0, er).capacitance_matrix()
    out["reciprocity_err"] = np.max(abs(c1 - c1.T)) / c1[0, 0]
    out["scale_err"] = np.max(abs(c1 - c2)) / c1[0, 0]
    assert np.all(np.linalg.eigvalsh(c1) > 0) and c1[0, 2] < 0
    # 4. 裏面金属なしでは全モードの eps_eff が (1+er)/2 なので k_L = k_C
    cp = CoplanarStrips(e, 1.0, er).coupling(0, 2)
    out["kL_minus_kC"] = abs(cp["k_L"] - cp["k_C"])
    # 5. 開放端の短い結合区間は集中容量 Cc の結果 Q = C'ell/(Z*w*Cc^2) に一致する
    f0, z, ee, cm = 5e9, 50.0, 5.6, 10e-12
    r = qext_tline(f0, "quarter", z, ee, 0.0, 0.01, cm, 0.0, z, ee)
    cc = cm * 0.01e-3
    lumped = np.pi / (2 * 2 * np.pi * f0 * z) / (z * 2 * np.pi * f0 * cc ** 2)
    out["qext_lumped_limit_err"] = abs(r["Q_C"] / lumped - 1)
    for key, tol in [("cpw_rel_err", 1e-9), ("cbcpw_rel_err", 1e-9),
                     ("reciprocity_err", 1e-9), ("scale_err", 1e-8),
                     ("kL_minus_kC", 1e-9), ("qext_lumped_limit_err", 1e-4)]:
        assert out[key] < tol, (key, out[key])
    return out


if __name__ == "__main__":
    for k, v in verify().items():
        print(f"検証 {k:24s}: {v:.2e}")
    print("検証に合格。\n")

    # 例: 規定の基板上で、中央グラウンドを挟んで並ぶフィードラインFと共振器R
    print(f"基板: {SUBSTRATE['name']}, eps_r = {SUBSTRATE['eps_r']}")
    g = dict(wf=0.32, wr=0.32, sfo=0.15, sfi=0.15, sri=0.15, sro=0.15, wg=0.20)
    for h in [None, SUBSTRATE["h_mm"]]:
        cp = CoplanarStrips(pair_edges(**g), 1.0, SUBSTRATE["eps_r"], h_mm=h).coupling(0, 2)
        tag = "裏面金属なし" if h is None else f"裏面G h={h} mm"
        print(f"[{tag}]")
        print(f"  c_m = {cp['c_m']*1e12:.3f} pF/m (= fF/mm),  l_m = {cp['l_m']*1e9:.3f} nH/m")
        print(f"  k_C = {cp['k_C']:.4f},  k_L = {cp['k_L']:.4f}")
        print(f"  Z_F = {cp['z_feed']:.1f} Ω,  eps_eff = {cp['eps_eff_feed']:.3f}")
        for start, label in [(0.0, "開放端側"), (None, "短絡端側")]:
            ell = 0.25 * C0 / (5e9 * np.sqrt(cp["eps_eff_res"])) * 1e3
            s0 = 0.0 if start == 0.0 else ell - 1.0
            q = qext_tline(5e9, "quarter", cp["z_res"], cp["eps_eff_res"], s0, 1.0,
                           cp["c_m"], cp["l_m"], cp["z_feed"], cp["eps_eff_feed"])
            print(f"  λ/4 @5 GHz、{label}で1 mm結合: Q_ext = {q['Q_ext']:.3g} "
                  f"(容量のみ {q['Q_C']:.3g}, 誘導のみ {q['Q_L']:.3g})")
