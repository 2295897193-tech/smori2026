"""等尺のレイアウト描画とDXF出力。

設計は、実寸の入った図面と、基板屋やCADが開けるファイルになるまで完了しない。
形状を文章で説明すると、等尺の図なら一目でわかる誤りが隠れる。逃げの重なり、
半波長もあるパッド、配線の上に乗ったビアなど。

ここではすべてミリメートルで扱う。基板製造とDXFの利用者がそうしているからである。
計算スクリプトはメートルで動く。境界で一度だけ変換し、どちらなのか読み手にわかるよう
変数名を付けること。

自己テスト:  python layout.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

COPPER = "#c8813f"
COPPER_EDGE = "#8a5420"
GROUND = "#d9a86b"
SUBSTRATE = "#cfc9bb"
VIA = "#4a4a48"
ACCENT = "#c0392b"


def use_cjk_font():
    """日本語ラベルを有効にする。CJK文字を描く前に呼ぶこと。呼ばないと
    matplotlib はすべての字を黙って豆腐(白抜きの四角)で描く。"""
    import matplotlib.font_manager as fm
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"):
        try:
            fm.fontManager.addfont(path)
            plt.rcParams["font.family"] = fm.FontProperties(fname=path).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True
        except Exception:
            continue
    return False


class Layout:
    """図形を一度集め、同じデータから図とDXFの両方を出力する。

    真実の源を1つに保つことが重要である。別々に作った図面とDXFはやがて食い違い、
    製造に回るのは誰も確認していないほうになる。
    """

    def __init__(self, board=None):
        self.shapes = []          # (レイヤ, 種別, パラメータ)
        self.board = board        # (x0, y0, w, h) [mm]

    def rect(self, x0, y0, w, h, layer="signal"):
        self.shapes.append((layer, "rect", (x0, y0, w, h)))
        return self

    def poly(self, points, layer="signal"):
        self.shapes.append((layer, "poly", list(points)))
        return self

    def via(self, x, y, r=0.15):
        self.shapes.append(("vias", "circle", (x, y, r)))
        return self

    def via_row(self, x0, x1, y, pitch=1.0, r=0.15):
        n = max(int(abs(x1 - x0) / pitch), 1)
        for x in np.linspace(x0, x1, n + 1):
            self.via(x, y, r)
        return self

    def via_column(self, x, y0, y1, pitch=1.0, r=0.15):
        n = max(int(abs(y1 - y0) / pitch), 1)
        for y in np.linspace(y0, y1, n + 1):
            self.via(x, y, r)
        return self

    # ------------------------------------------------------------------ render
    def render(self, ax, title=None):
        style = {"signal": (COPPER, COPPER_EDGE, 0.7, 3),
                 "ground": (GROUND, COPPER_EDGE, 0.6, 1),
                 "keepout": ("none", ACCENT, 1.3, 5),
                 "sample": ("#5b8f7a", "#2f5a49", 0.8, 6),
                 "vias": (VIA, "none", 0, 7)}
        ax.set_aspect("equal")
        if self.board:
            x0, y0, w, h = self.board
            ax.add_patch(Rectangle((x0, y0), w, h, fc=SUBSTRATE,
                                   ec="#7a756a", lw=1.0, zorder=0))
        for layer, kind, p in self.shapes:
            fc, ec, lw, z = style.get(layer, style["signal"])
            ls = (0, (5, 3)) if layer == "keepout" else "-"
            if kind == "rect":
                ax.add_patch(Rectangle(p[:2], p[2], p[3], fc=fc, ec=ec,
                                       lw=lw, ls=ls, zorder=z))
            elif kind == "poly":
                ax.add_patch(Polygon(p, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
            elif kind == "circle":
                ax.add_patch(Circle(p[:2], p[2], fc=fc, ec="none", zorder=z))
        ax.set_xlabel("x (mm)", fontsize=9)
        ax.set_ylabel("y (mm)", fontsize=9)
        ax.tick_params(labelsize=8)
        if title:
            ax.set_title(title, fontsize=11, loc="left", pad=8)
        if self.board:
            x0, y0, w, h = self.board
            ax.set_xlim(x0 - 0.05 * w, x0 + 1.05 * w)
            ax.set_ylim(y0 - 0.05 * h, y0 + 1.05 * h)
        return ax

    def save_png(self, path, title=None, figsize=(10, 7), dpi=200):
        fig, ax = plt.subplots(figsize=figsize)
        self.render(ax, title)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return path

    # --------------------------------------------------------------------- dxf
    def save_dxf(self, path):
        import ezdxf
        doc = ezdxf.new("R2010", setup=True)
        doc.units = 13                                    # ミリメートル
        msp = doc.modelspace()
        colors = {"signal": 30, "ground": 42, "keepout": 1, "vias": 5,
                  "sample": 3, "outline": 7}
        for name, col in colors.items():
            if name not in doc.layers:
                doc.layers.add(name.upper(), color=col)
        if self.board:
            x0, y0, w, h = self.board
            msp.add_lwpolyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
                               close=True, dxfattribs={"layer": "OUTLINE"})
        for layer, kind, p in self.shapes:
            lay = layer.upper()
            if kind == "rect":
                x0, y0, w, h = p
                msp.add_lwpolyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h),
                                    (x0, y0 + h)], close=True,
                                   dxfattribs={"layer": lay})
            elif kind == "poly":
                msp.add_lwpolyline(p, close=True, dxfattribs={"layer": lay})
            elif kind == "circle":
                msp.add_circle(p[:2], p[2], dxfattribs={"layer": lay})
        doc.saveas(path)
        return path


def dimension(ax, p0, p1, label, offset=0.0, color="#333", fontsize=8.5):
    """寸法線とラベルを描く。図面には実数値を入れること。
    寸法のない図は他人が検証できない。"""
    (x0, y0), (x1, y1) = p0, p1
    ax.annotate("", xy=(x0, y0), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="<|-|>", color=color, lw=1.0))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + offset, label, ha="center",
            va="bottom", fontsize=fontsize, color=color)


if __name__ == "__main__":
    lay = Layout(board=(-6, -3, 12, 9))
    lay.rect(-6, -3, 12, 2.7, layer="ground")
    lay.rect(-6, 0.29, 12, 2.5, layer="ground")
    lay.rect(-6, -0.14, 12, 0.28)
    lay.rect(-1.5, 1.0, 3.0, 2.5)
    lay.rect(-0.05, 3.5, 0.10, 1.0)
    lay.via_row(-5, 5, -0.9)
    p = lay.save_png("/tmp/layout_selftest.png", title="self-test")
    d = lay.save_dxf("/tmp/layout_selftest.dxf")
    print("出力:", p, "および", d)
