from pathlib import Path

import ezdxf
import matplotlib.pyplot as plt
from ezdxf.addons.drawing import RenderContext, Frontend
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend


DXF_FILE = Path("output/resonator_design.dxf")
PNG_FILE = Path("output/resonator_preview.png")


doc = ezdxf.readfile(DXF_FILE)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])

ctx = RenderContext(doc)

backend = MatplotlibBackend(ax)

Frontend(ctx, backend).draw_layout(doc.modelspace())

ax.set_aspect("equal")

fig.savefig(
    PNG_FILE,
    dpi=200,
    bbox_inches="tight"
)

print(f"Preview written to {PNG_FILE}")