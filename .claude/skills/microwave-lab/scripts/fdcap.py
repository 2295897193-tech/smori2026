"""平面構造のための2次元有限差分容量ソルバ。

容量が効いてくるのに信頼できる閉形式がない場面で使う。コプレーナの結合ギャップ、
インターディジタルキャパシタ、近くのグラウンドへの浮遊結合など。これらはまさに、
文献の式どうしが2倍食い違う量であり、ひとつ間違えると結合設計が静かに壊れる。

モデル:誘電体板の上面にある厚さゼロの導体、その下のベタグラウンド、上は空気。
一様格子上でラプラス方程式を解き、導体表面でガウスの法則から電荷を取り出す。
結果は導体に沿った単位長あたり [F/m]。

直感では見えないことが2つ見える。
  - コプレーナギャップの直下に近いグラウンドは、面内結合を強く遮蔽する。同じ
    100 µm ギャップが、0.1 mm 基板では約 7 fF/mm、0.7 mm 基板では約 50 fF/mm。
    薄い基板では不可能な結合方式が、厚い基板では容易になる。
  - インターディジタルの占有面積あたり容量は 1/ピッチ で効く。したがって IDC が
    平行平板に勝つかどうかを決めるのは基板ではなく、プロセスの最小寸法である。

精度は電界が発散する導体端付近の格子分解能で決まる。最小ギャップに最低10セルを取り、
セル寸法を半分にして収束を確認すること。10〜20%動くなら格子が粗い。

自己テスト:  python fdcap.py
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

EPS0 = 8.8541878128e-12


def capacitance(spans_a, spans_b, h, er, cell=5e-6, zmax=None,
                ymin=None, ymax=None, margin=1.5e-3):
    """2つの導体群のあいだの、単位長あたりの相互容量と自己容量。

    spans_a, spans_b : 上面での (y開始, y終了) の組のリスト [m]。
                       群Aを1 V、群Bとグラウンドを0 Vに固定する。
    h                : 基板厚(その底面がグラウンド)
    er               : 基板の比誘電率
    cell             : 格子間隔。最小ギャップに10セル以上必要
    zmax             : 空気領域の高さ。既定は 3*h。構造が h に比べて広ければ増やす

    (C_ab, C_ag) を [F/m] で返す。C_ab は2群間の相互容量、C_ag は群Aからグラウンドへの
    容量。結合容量が欲しいときは C_ab、ある構造が共振器に加える負荷が欲しいときは
    C_ab + C_ag を使う。相手側の電極はたいていRF的にグラウンドにあるからである。
    """
    zmax = zmax if zmax is not None else max(3 * h, 1.0e-3)
    allspans = list(spans_a) + list(spans_b)
    lo = min(s[0] for s in allspans)
    hi = max(s[1] for s in allspans)
    ymin = ymin if ymin is not None else lo - margin
    ymax = ymax if ymax is not None else hi + margin

    ny = int(round((ymax - ymin) / cell))
    nz = int(round(zmax / cell))
    if ny * nz > 4_000_000:
        raise ValueError("grid too large; coarsen `cell` or shrink the domain")
    y = ymin + (np.arange(ny) + 0.5) * cell
    kc = int(round(h / cell))
    if kc < 4:
        raise ValueError("substrate too thin for this cell size")

    eps = np.where((np.arange(nz)[:, None] + 0.5) * cell < h, er, 1.0) * EPS0
    eps = np.repeat(eps, ny, axis=1)

    def mask(spans):
        m = np.zeros(ny, bool)
        for a, b in spans:
            m |= (y >= a) & (y <= b)
        return m

    ma, mb = mask(spans_a), mask(spans_b)
    if (ma & mb).any():
        raise ValueError("conductor sets overlap")

    fixed = np.zeros((nz, ny), bool)
    fixed[0, :] = True          # グラウンドプレーン
    fixed[-1, :] = True         # 遠方境界
    fixed[kc, ma] = True
    fixed[kc, mb] = True
    free = ~fixed
    idx = -np.ones((nz, ny), int)
    idx[free] = np.arange(free.sum())

    vfix = np.zeros((nz, ny))
    vfix[kc, ma] = 1.0

    kk, jj = np.where(free)
    ii = idx[free]
    rows, cols, vals = [], [], []
    rhs = np.zeros(free.sum())
    diag = np.zeros(free.sum())
    for dk, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        k2, j2 = kk + dk, jj + dj
        ok = (k2 >= 0) & (k2 < nz) & (j2 >= 0) & (j2 < ny)
        k2c, j2c = np.clip(k2, 0, nz - 1), np.clip(j2, 0, ny - 1)
        e = 0.5 * (eps[kk, jj] + eps[k2c, j2c])
        e = np.where(ok, e, eps[kk, jj])          # 側壁はノイマン条件
        diag += np.where(ok, e, 0.0)
        m = ok & free[k2c, j2c]
        rows.append(ii[m]); cols.append(idx[k2c[m], j2c[m]]); vals.append(-e[m])
        fx = ok & ~free[k2c, j2c]
        np.add.at(rhs, ii[fx], (e * vfix[k2c, j2c])[fx])
    rows.append(ii); cols.append(ii); vals.append(diag)
    mat = sp.csr_matrix((np.concatenate(vals),
                         (np.concatenate(rows), np.concatenate(cols))),
                        shape=(free.sum(),) * 2)
    v = vfix.copy()
    v[free] = spl.spsolve(mat.tocsc(), rhs)

    def charge(m):
        below = 0.5 * (eps[kc, m] + eps[kc - 1, m]) * (v[kc, m] - v[kc - 1, m])
        above = 0.5 * (eps[kc, m] + eps[kc + 1, m]) * (v[kc, m] - v[kc + 1, m])
        return np.sum(below + above)

    qb = charge(mb)
    qa = charge(ma)
    return -qb, qa + qb


def coplanar_gap(w_a, w_b, gap, h, er, **kw):
    """コプレーナに並んだ2導体の、1本のギャップを挟んだ単位長あたりの結合。"""
    a = (-w_a - gap / 2, -gap / 2)
    b = (gap / 2, gap / 2 + w_b)
    return capacitance([a], [b], h, er, **kw)


def interdigital(n_fingers, finger_w, gap, h, er, **kw):
    """指が交互に並ぶインターディジタルキャパシタ。

    (C_ab, C_ag, 占有幅) を返す。C_ab を占有幅で割ると単位面積あたりの容量になり、
    これが平行平板の eps0*er/h と比較すべき数値である。
    """
    pitch = finger_w + gap
    width = n_fingers * finger_w + (n_fingers - 1) * gap
    spans_a, spans_b = [], []
    for i in range(n_fingers):
        s = (-width / 2 + i * pitch, -width / 2 + i * pitch + finger_w)
        (spans_a if i % 2 == 0 else spans_b).append(s)
    cab, cag = capacitance(spans_a, spans_b, h, er, **kw)
    return cab, cag, width


if __name__ == "__main__":
    print("コプレーナ結合: 幅広導体間 100 µm ギャップ")
    for h in (0.101e-3, 0.70e-3):
        er = 3.66 if h < 0.3e-3 else 10.2
        c, _ = coplanar_gap(2e-3, 2e-3, 100e-6, h, er, cell=10e-6)
        print(f"  t={h*1e3:.3f} mm, er={er:<5} -> {c*1e12:6.1f} fF/mm")
    print("\nIDC の容量密度 vs ピッチ (er=10.2, t=0.70 mm)")
    plate = EPS0 * 10.2 / 0.70e-3
    print(f"  平行平板の基準値               {plate*1e12/1e6:6.3f} pF/mm^2")
    for wg in (50e-6, 100e-6, 150e-6):
        n = 21 if wg >= 100e-6 else 41
        cab, _, width = interdigital(n, wg, wg, 0.70e-3, 10.2,
                                     cell=min(5e-6, wg / 10))
        print(f"  w=g={wg*1e6:3.0f} um, N={n:<3} -> "
              f"{cab*1e12/(width*1e3)/1e3:6.3f} pF/mm^2")
