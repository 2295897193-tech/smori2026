"""授業で使う基板のデータ。

設計計算では、ここの値を import して使う。値を手で打ち直すと、いずれどこかで
食い違う。新しい基板を使うときはここに1行追加し、DEFAULT を変える。

長さは mm(CLAUDE.md の規則)。eps_r はメーカーが示す「設計用」比誘電率で、
「試験法による」値(process value)ではない。両者は数%違い、共振周波数に効く。
裏面金属の有無は基板ではなく設計で決まるので、ここには含めない。
"""

RO3210 = dict(
    name="Rogers RO3210",
    eps_r=10.8,          # 設計用比誘電率
    h_mm=0.7,            # 基板厚 [mm]
    t_cu_mm=0.018,       # 銅厚 [mm]
    tan_delta=0.0027,    # 誘電正接
    metal="Cu",
)

DEFAULT = RO3210         # 規定の基板


if __name__ == "__main__":
    for k, v in DEFAULT.items():
        print(f"{k:10s}: {v}")
