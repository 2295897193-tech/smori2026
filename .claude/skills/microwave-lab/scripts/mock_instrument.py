"""実機なしで測定コードを開発するための模擬装置。

本物のVNAに触れる前に、クラスを書き、デバッグし、単体テストできる。教育用の実験室で
これが効く理由は3つある。ハードウェアは数が少なく共有であること、マグネットを速く
掃引しすぎるバグは高くつくこと、そして1秒で反復できる学生は装置が空くのを待つ学生より
速く学ぶことである。

これらのオブジェクトは `write` と `query` を通してSCPI風の文字列をやりとりする。
`pyvisa` のリソースオブジェクトと同じインタフェースなので、実機への差し替えは1行で済む:

    inst = MockVNA()                                    # 開発時
    inst = pyvisa.ResourceManager().open_resource(addr) # 実機

模擬VNAはノイズ付きのハンガー共振器応答を返すので、これに対して書いたフィッティング
処理は本当に試される。掃引点数の上限、離散的なIF帯域幅、出力の範囲といった実機の
制約もいくつか課している。装置のリミットを無視した制御コードは、実機の上でデバッグの
面倒な形で失敗するからである。

自己テスト:  python mock_instrument.py
"""

import time
import numpy as np


class MockInstrumentError(RuntimeError):
    """実機なら拒否するコマンドに対して送出される。"""


class MockVNA:
    """側方結合した共振器の応答を返す2ポートのベクトルネットワークアナライザ。

    引数は貫通線路にぶら下がった共振器に対応する。f0、無負荷Q、結合Q。既定値は
    ほどよいディップを持つ5 GHzのPCB共振器。
    """

    MAX_POINTS = 20001
    IF_BANDWIDTHS = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000)
    POWER_RANGE = (-60.0, 10.0)

    def __init__(self, f0=5.0e9, q0=83.0, qc=108.0, noise_db=0.02, seed=0,
                 sweep_time_scale=0.0):
        self.f0, self.q0, self.qc = f0, q0, qc
        self.noise_db = noise_db
        self.rng = np.random.default_rng(seed)
        self.sweep_time_scale = sweep_time_scale   # 1点あたりの秒数。0 なら即時
        self.start = 4.5e9
        self.stop = 5.5e9
        self.points = 1601
        self.if_bw = 1000
        self.power = -10.0
        self.averaging = 1
        self._output = True

    # ---------------------------------------------------------------- トランスポート
    def write(self, cmd):
        c = cmd.strip().upper()
        if c.startswith("SENS:FREQ:STAR"):
            self.start = float(c.split()[-1])
        elif c.startswith("SENS:FREQ:STOP"):
            self.stop = float(c.split()[-1])
        elif c.startswith("SENS:SWE:POIN"):
            n = int(float(c.split()[-1]))
            if not 2 <= n <= self.MAX_POINTS:
                raise MockInstrumentError(f"掃引点数 {n} は範囲外です")
            self.points = n
        elif c.startswith("SENS:BAND"):
            b = float(c.split()[-1])
            if b not in self.IF_BANDWIDTHS:
                raise MockInstrumentError(
                    f"IF帯域幅 {b} は選択肢 {self.IF_BANDWIDTHS} にありません")
            self.if_bw = b
        elif c.startswith("SOUR:POW"):
            p = float(c.split()[-1])
            if not self.POWER_RANGE[0] <= p <= self.POWER_RANGE[1]:
                raise MockInstrumentError(f"出力 {p} dBm は範囲外です")
            self.power = p
        elif c.startswith("SENS:AVER:COUN"):
            self.averaging = max(1, int(float(c.split()[-1])))
        elif c.startswith("OUTP"):
            self._output = c.split()[-1] in ("1", "ON")
        elif c.startswith("*CLS") or c.startswith("INIT"):
            pass
        else:
            raise MockInstrumentError(f"未知のコマンドです: {cmd!r}")

    def query(self, cmd):
        c = cmd.strip().upper()
        if c.startswith("*IDN"):
            return "MockCorp,VNA-5000,SIM0001,1.0"
        if c.startswith("*OPC"):
            return "1"
        if c.startswith("SENS:FREQ:STAR"):
            return f"{self.start:.6e}"
        if c.startswith("SENS:FREQ:STOP"):
            return f"{self.stop:.6e}"
        if c.startswith("SENS:SWE:POIN"):
            return str(self.points)
        if c.startswith("CALC:DATA"):
            f, s = self.sweep()
            return ",".join(f"{v:.9e}" for v in
                            np.column_stack([s.real, s.imag]).ravel())
        raise MockInstrumentError(f"未知のクエリです: {cmd!r}")

    # ------------------------------------------------------------------ 物理
    def sweep(self):
        """(周波数, 複素S21) を返す。ノイズは実機の受信機と同様、IF帯域幅の平方根と
        平均化回数の平方根で減る。"""
        if not self._output:
            raise MockInstrumentError("信号源が停止しています")
        if self.sweep_time_scale:
            time.sleep(self.points * self.sweep_time_scale)
        f = np.linspace(self.start, self.stop, self.points)
        ql = 1 / (1 / self.q0 + 1 / self.qc)
        s = 1 - (ql / self.qc) / (1 + 2j * ql * (f - self.f0) / self.f0)
        scale = self.noise_db * np.sqrt(self.if_bw / 1000) / np.sqrt(self.averaging)
        s = s * (1 + scale * self.rng.standard_normal(f.size))
        s = s + 1j * scale * self.rng.standard_normal(f.size)
        return f, s


class MockMagnet:
    """ランプレート制限つきの超伝導マグネット電源。

    制限は助言ではなく強制である。磁場を瞬時に設定するクラスは実機をクエンチさせる
    クラスであり、その失敗はクライオスタットの中ではなく開発中に表に出るべきである。
    """

    MAX_FIELD = 9.0            # テスラ
    MAX_RATE = 0.05            # テスラ毎秒

    def __init__(self, field=0.0, time_scale=0.0):
        self.field = field
        self.target = field
        self.rate = 0.01
        self.time_scale = time_scale
        self._t = time.monotonic()

    def write(self, cmd):
        c = cmd.strip().upper()
        if c.startswith("FIELD:TARG"):
            t = float(c.split()[-1])
            if abs(t) > self.MAX_FIELD:
                raise MockInstrumentError(f"目標磁場 {t} T が上限 {self.MAX_FIELD} T を超えています")
            self.target = t
        elif c.startswith("FIELD:RATE"):
            r = float(c.split()[-1])
            if not 0 < r <= self.MAX_RATE:
                raise MockInstrumentError(f"ランプレート {r} T/s が上限 {self.MAX_RATE} を超えています")
            self.rate = r
        elif c.startswith("RAMP"):
            dt = abs(self.target - self.field) / self.rate
            if self.time_scale:
                time.sleep(dt * self.time_scale)
            self.field = self.target
        else:
            raise MockInstrumentError(f"未知のコマンドです: {cmd!r}")

    def query(self, cmd):
        c = cmd.strip().upper()
        if c.startswith("*IDN"):
            return "MockCorp,MAGNET-9T,SIM0002,1.0"
        if c.startswith("FIELD:CURR"):
            return f"{self.field:.6f}"
        if c.startswith("STAT"):
            return "HOLD" if abs(self.field - self.target) < 1e-9 else "RAMPING"
        raise MockInstrumentError(f"未知のクエリです: {cmd!r}")


def fit_hanger(f, s21):
    """ハンガー型共振の最小二乗フィット。(f0, Q_L, Q_c, Q_0) を返す。

    学生の取得コードが初日からデータを渡せる相手を用意しておくためのもの。|S21| ではなく
    複素応答をフィットすることが Q_c と Q_0 の分離を可能にする。振幅だけでは弱結合と
    過結合を区別できず、この誤りは早い段階で見せる価値がある。
    """
    from scipy.optimize import least_squares
    mag = np.abs(s21)
    i0 = int(np.argmin(mag))
    f0 = f[i0]
    depth = max(1 - mag[i0], 1e-3)
    half = np.where(mag < (1 + mag[i0]) / 2)[0]
    bw = max(f[half[-1]] - f[half[0]], (f[1] - f[0]) * 3) if half.size > 1 else 1e6
    p0 = [f0, f0 / bw, (f0 / bw) / depth]

    def resid(p):
        f0_, ql, qc = p
        m = 1 - (ql / qc) / (1 + 2j * ql * (f - f0_) / f0_)
        return np.concatenate([(m - s21).real, (m - s21).imag])

    r = least_squares(resid, p0, x_scale=[f0, 100, 100])
    f0_, ql, qc = r.x
    q0 = 1 / max(1 / ql - 1 / qc, 1e-9)
    return f0_, ql, qc, q0


if __name__ == "__main__":
    vna = MockVNA()
    print("IDN  :", vna.query("*IDN?"))
    vna.write("SENS:FREQ:STAR 4.8e9")
    vna.write("SENS:FREQ:STOP 5.2e9")
    vna.write("SENS:SWE:POIN 1601")
    vna.write("SENS:BAND 1000")
    f, s = vna.sweep()
    f0, ql, qc, q0 = fit_hanger(f, s)
    print(f"推定 : f0={f0/1e9:.5f} GHz  Q_L={ql:.1f}  Q_c={qc:.1f}  Q_0={q0:.1f}")
    print(f"真値 : f0={vna.f0/1e9:.5f} GHz  Q_c={vna.qc:.1f}  Q_0={vna.q0:.1f}")
    try:
        vna.write("SENS:BAND 1234")
    except MockInstrumentError as e:
        print("想定どおり拒否 :", e)
    mag = MockMagnet()
    mag.write("FIELD:RATE 0.02")
    mag.write("FIELD:TARG 1.5")
    mag.write("RAMP")
    print("マグネット :", mag.query("FIELD:CURR?"), "T,", mag.query("STAT?"))
    try:
        mag.write("FIELD:RATE 5.0")
    except MockInstrumentError as e:
        print("想定どおり拒否 :", e)
