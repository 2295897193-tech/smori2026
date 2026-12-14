"""伝送線路と共振器の閉形式計算。

長さはメートル、周波数はヘルツ、インピーダンスはオーム。全体をSIで統一している。
この分野で黙って間違った答えが出る原因のほとんどは、紛れ込んだ1000倍である。

精度について。ここのマイクロストリップとCPWの式は準静的で、PCBプロセスで作れる
形状に対しては数%の精度がある。放射・高次モード・接合部の不連続については何も
言っていない。電磁界シミュレーションの出発点であって、代わりではない。

自己テスト:  python txline.py
"""

import numpy as np
from scipy.special import ellipk
from scipy.optimize import brentq

C0 = 2.99792458e8
MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
RHO_CU = 1.68e-8


# ----------------------------------------------------------------- conductor loss
def skin_depth(f, rho=RHO_CU, mu=MU0):
    """表皮深さ。銅では5 GHzで0.92 µm。指定しうるどの銅厚よりも薄く、
    銅厚がRF抵抗にほとんど効かないのはこのためである。"""
    return np.sqrt(rho / (np.pi * f * mu))


def sheet_resistance(f, rho=RHO_CU, roughness_factor=2.0):
    """RFシート抵抗 [Ω/sq]。

    roughness_factor は表面粗さとストリップ端での電流集中をまとめた係数。数GHzでの
    標準的なPCB銅なら 2.0 が現実的な既定値。超低粗度銅では 1.3〜1.5、重要な場合は実測する。
    """
    return roughness_factor * rho / skin_depth(f, rho)


# ----------------------------------------------------------------- microstrip
def microstrip(w, h, er):
    """Hammerstad のマイクロストリップ式。(Z0, eps_eff) を返す。"""
    u = w / h
    ee = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 / u)
    if u <= 1:
        z = 60 / np.sqrt(ee) * np.log(8 / u + u / 4)
    else:
        z = 120 * np.pi / (np.sqrt(ee) * (u + 1.393 + 0.667 * np.log(u + 1.444)))
    return z, ee


def microstrip_width_for(z0, h, er, lo=1e-6, hi=50e-3):
    """目標インピーダンスを与える線幅。"""
    return brentq(lambda w: microstrip(w, h, er)[0] - z0, lo, hi)


def line_LC(w, h, er):
    """マイクロストリップの単位長あたりインダクタンスと容量 [H/m], [F/m]。"""
    z, ee = microstrip(w, h, er)
    return z * np.sqrt(ee) / C0, np.sqrt(ee) / (z * C0)


# ----------------------------------------------------------------- CPW
def _kk(k):
    k = np.clip(k, 1e-12, 1 - 1e-12)
    return ellipk(k ** 2) / ellipk(1 - k ** 2)


def cpw(w, g, er, h=None):
    """コプレーナ線路。(Z0, eps_eff) を返す。

    h は裏打ちグラウンドの深さ。厚い基板上の真性CPWでは None を渡す。導体裏打ちCPWは
    真性CPWとかなり違う挙動を示す。グラウンドが近いと戻り電流の大部分がそちらを流れ、
    構造としてはコプレーナのガードを持つマイクロストリップに近くなる。実用上の帰結として、
    Z0 はほぼ w だけで決まり、ギャップ g は効きの弱いつまみになる。形状を確定する前に
    両方の感度を確認すること。
    """
    a, b = w / 2, w / 2 + g
    k1 = a / b
    if h is None:
        ee = (er + 1) / 2
        return 30 * np.pi / np.sqrt(ee) / _kk(k1), ee
    k3 = np.tanh(np.pi * a / (2 * h)) / np.tanh(np.pi * b / (2 * h))
    r1, r3 = _kk(k1), _kk(k3)
    ee = (1 + er * r3 / r1) / (1 + r3 / r1)
    return 60 * np.pi / np.sqrt(ee) / (r1 + r3), ee


def cpw_finite_substrate(w, g, er, h):
    """裏面金属のない有限厚 h の基板上のCPW(下は空気)。(Z0, eps_eff) を返す。

    Veyres-Hanna の部分容量法。基板厚が断面幅 w+2g と同程度になると、基板の下の空気へ
    電界が漏れて eps_eff が (er+1)/2 より下がり、λ/4 が長くなる。h→∞ で cpw(h=None) に戻る。
    """
    a, b = w / 2, w / 2 + g
    k2 = np.sinh(np.pi * a / (2 * h)) / np.sinh(np.pi * b / (2 * h))
    ee = 1 + 0.5 * (er - 1) * _kk(k2) / _kk(a / b)
    return 30 * np.pi / np.sqrt(ee) / _kk(a / b), ee


def cpw_conductor_alpha(w, g, t, f, eps_eff, roughness_factor=1.5):
    """CPWの導体損 [Np/m](中心導体と両側グラウンド、端部の電流集中を含む)。

    Owyang-Wu の式(Gupta et al., Microstrip Lines and Slotlines)。金属厚 t は端部の
    電流集中を打ち切る長さとして対数で効く。t << w, g で有効。端部集中は式に含まれるので
    roughness_factor は表面粗さだけを表す(平滑 1.0、標準的なPCB銅で 1.5〜2.0)。
    """
    a, b = w / 2, w / 2 + g
    k = a / b
    rs = sheet_resistance(f, roughness_factor=roughness_factor)
    edge = lambda r: (np.pi + np.log(4 * np.pi * r * (1 - k) / (t * (1 + k)))) / r
    return (rs * np.sqrt(eps_eff) / (480 * np.pi * ellipk(k ** 2) * ellipk(1 - k ** 2)
                                     * (1 - k ** 2)) * (edge(a) + edge(b)))


def dielectric_q(er, eps_eff, tan_delta):
    """準TEM線路の誘電損だけによるQ。電界のうち誘電体に入る割合(充填率)で tanδ を薄める。"""
    q_fill = (eps_eff - 1) / (er - 1)
    return eps_eff / (er * q_fill * tan_delta)


def cpw_width_for(z0, g, er, h=None, lo=10e-6, hi=20e-3):
    """ギャップを固定したとき、目標インピーダンスを与える中心導体幅。"""
    return brentq(lambda w: cpw(w, g, er, h)[0] - z0, lo, hi)


def guided_wavelength(f, eps_eff):
    """導波波長。集中定数として扱える限界はおよそ lambda_g/10 で、
    それより大きい構造は分布定数として扱わなければならない。"""
    return C0 / (f * np.sqrt(eps_eff))


# ----------------------------------------------------------------- SIR
def sir_stub_length(f, z_hi, ee_hi, l_hi, z_lo, ee_lo, c_end=0.0):
    """対称な半波長ステップインピーダンス共振器のオープンスタブ長。

    SIR は、細い高インピーダンス区間(中央が電流最大かつ電圧の節)の両端を、幅の広い
    低インピーダンスのオープンスタブ(電圧最大)で終端した構造である。「キャパシタ」が
    集中定数として扱うには大きすぎるとき、常にこれが正しいモデルになる。共振条件
    tan(th1)*tan(th2) = Z_lo/Z_hi が分布定数的な振る舞いを厳密に扱い、分布定数の
    スタブは同じ面積の静的な平行平板のおよそ2倍の容量を与える。

    l_hi は高Z区間の全長。返すスタブ長は片側あたり。c_end は開放端に負荷される集中
    容量(インターディジタルの指、結合構造など)で、素の開放端なら 0 を渡す。
    """
    w = 2 * np.pi * f
    b_hi, b_lo = w * np.sqrt(ee_hi) / C0, w * np.sqrt(ee_lo) / C0
    th1 = b_hi * l_hi / 2
    if c_end == 0.0:
        return np.arctan((z_lo / z_hi) / np.tan(th1)) / b_lo
    zl = 1 / (1j * w * c_end)

    def f_(ls):
        t2 = b_lo * ls
        za = z_lo * (zl + 1j * z_lo * np.tan(t2)) / (z_lo + 1j * zl * np.tan(t2))
        return np.imag(za + 1j * z_hi * np.tan(th1))

    return brentq(f_, 1e-5, 0.9 * np.pi / (2 * b_lo))


def sir_analyse(f, w_hi, l_hi, w_lo, h, er, tand, roughness=2.0):
    """対称SIRの完全な解析。スタブ長、無負荷Q、電流最大点での等価直列抵抗、全長を
    辞書で返す。

    磁場強度にとって効くのは R_eq である。電流最大点の電流は sqrt(2*P_吸収/R_eq) なので、
    R_eq を最小化することが、与えられた入力電力に対して磁場を最大化することに等しい。
    """
    wr = 2 * np.pi * f
    z1, ee1 = microstrip(w_hi, h, er)
    z2, ee2 = microstrip(w_lo, h, er)
    b1, b2 = wr * np.sqrt(ee1) / C0, wr * np.sqrt(ee2) / C0
    l2 = sir_stub_length(f, z1, ee1, l_hi, z2, ee2)
    th1 = b1 * l_hi / 2
    l1p, c1p = z1 * np.sqrt(ee1) / C0, np.sqrt(ee1) / (z1 * C0)
    l2p, c2p = z2 * np.sqrt(ee2) / C0, np.sqrt(ee2) / (z2 * C0)

    x = np.linspace(0, l_hi / 2, 800)
    u = np.linspace(0, l2, 800)
    i1 = np.cos(b1 * x)
    v1 = -1j * z1 * np.sin(b1 * x)
    ie, ve = np.cos(th1), -1j * z1 * np.sin(th1)
    i2 = ie * np.cos(b2 * u) - 1j * (ve / z2) * np.sin(b2 * u)
    v2 = ve * np.cos(b2 * u) - 1j * z2 * ie * np.sin(b2 * u)

    energy = 2 * 2 * (0.25 * np.trapezoid(l1p * abs(i1) ** 2, x)
                      + 0.25 * np.trapezoid(l2p * abs(i2) ** 2, u))
    rs = sheet_resistance(f, roughness_factor=roughness)
    loss = 2 * (0.5 * np.trapezoid(rs / w_hi * abs(i1) ** 2, x)
                + 0.5 * np.trapezoid(rs / w_lo * abs(i2) ** 2, u)
                + 0.5 * np.trapezoid(wr * c1p * tand * abs(v1) ** 2, x)
                + 0.5 * np.trapezoid(wr * c2p * tand * abs(v2) ** 2, u))
    return dict(z_hi=z1, z_lo=z2, eps_hi=ee1, eps_lo=ee2, stub_length=l2,
                total_length=l_hi + 2 * l2, Q0=wr * energy / loss,
                R_eq=2 * loss, I_per_sqrt_W=np.sqrt(2 / (2 * loss)))


# ----------------------------------------------------------------- coupling
def hanger_response(f, f0, q0, qc):
    """貫通線路に側方結合した共振器の複素 S21。

    ディップの深さは 1 - Q_L/Q_c。このトポロジでの吸収電力の上限は50%で、Q_c = Q_0 で
    達する。臨界結合の1ポート反射測定はその2倍を届けるので、測定が何を必要とするかで
    トポロジを選ぶこと。
    """
    ql = 1 / (1 / q0 + 1 / qc)
    return 1 - (ql / qc) / (1 + 2j * ql * (f - f0) / f0)


def qc_from_coupling_cap(cc, c_node, f, r_line=25.0):
    """容量結合した共振器の外部Q。

    c_node は結合ノードにおける等価並列容量で、ノードアドミタンスを微分して得る。
    共振器の直列容量では**ない**。取り違えると C_c が簡単に2倍ずれる。r_line は
    ハンガー型では Z0/2 = 25 Ω(貫通線路が両方向に見えるため)、1ポート反射では
    Z0 = 50 Ω。
    """
    return c_node / (2 * np.pi * f * r_line * cc ** 2)


def coupling_cap_for_qc(qc, c_node, f, r_line=25.0):
    """目標の外部Qを与える結合容量。"""
    return np.sqrt(c_node / (2 * np.pi * f * r_line * qc))


def node_capacitance(y_of_omega, omega0, rel_step=1e-5):
    """ノードにおける等価並列容量。dIm(Y)/domega / 2 から求める。

    ノードアドミタンスを返す呼び出し可能オブジェクトを渡す。分布定数を含むどんな
    共振器トポロジについても、外部Qを決める容量を正直に得る方法がこれである。
    """
    dw = omega0 * rel_step
    return 0.5 * (np.imag(y_of_omega(omega0 + dw))
                  - np.imag(y_of_omega(omega0 - dw))) / (2 * dw)


def field_from_line(current, width):
    """平板ストリップ中央直上のRF磁場のピーク値 [T]。

    面電流近似 B = mu0*I/(2w)。中央の表面近傍でよく合う。磁場はストリップ端で大きく、
    表面から ~w の高さで落ちる。
    """
    return MU0 * current / (2 * width)


if __name__ == "__main__":
    f = 5e9
    print(f"銅の表皮深さ @5 GHz          : {skin_depth(f)*1e6:.2f} um")
    print(f"RFシート抵抗                 : {sheet_resistance(f)*1e3:.1f} mohm/sq")
    z, ee = microstrip(100e-6, 0.7e-3, 10.2)
    print(f"100µm線路 er=10.2 t=0.7mm    : Z0={z:.1f} ohm, eps_eff={ee:.2f}")
    g = 150e-6
    w = cpw_width_for(50.0, g, 10.2, h=0.7e-3)
    print(f"50Ω CBCPW  g=150µm           : w={w*1e6:.0f} um")
    r = sir_analyse(f, 100e-6, 1.0e-3, 3.0e-3, 0.7e-3, 10.2, 0.0022)
    print(f"SIR スタブ長                 : {r['stub_length']*1e3:.2f} mm")
    print(f"SIR Q0 / R_eq                : {r['Q0']:.0f} / {r['R_eq']:.2f} ohm")
    print(f"磁場 @1 W(吸収50%)          : "
          f"{field_from_line(np.sqrt(2*0.5/r['R_eq']), 100e-6)*1e3:.1f} mT")
