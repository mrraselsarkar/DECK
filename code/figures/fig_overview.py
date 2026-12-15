"""Fig. 1: overview of DECK (timeline of blocks + test pipeline)."""
import importlib.util
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

spec = importlib.util.spec_from_file_location(
    "paper_style", os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_style.py"))
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)
ps.apply()

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "paper", "fig_overview")

fig = plt.figure(figsize=(7.06, 2.02))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis("off")

GRAY_FILL = "#d9d9d9"
BLUE_FILL = "#a9c8e8"
RED_FILL = "#f2a3a3"


def block(x, y, w_used, w_gap, h, fill, edge):
    ax.add_patch(Rectangle((x, y), w_used, h, facecolor=fill, edgecolor=edge, lw=0.8))
    ax.add_patch(Rectangle((x + w_used, y), w_gap, h, facecolor="white", edgecolor=edge, lw=0.8,
                           hatch="////"))
    return x + w_used + w_gap


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 lw=0.9, color="black", shrinkA=0, shrinkB=0))


# ---------------- timeline (top row) ----------------
y0, h = 19.0, 5.0
ax.add_patch(Rectangle((1, y0), 14, h, facecolor=GRAY_FILL, edgecolor="black", lw=0.8))
ax.text(8, y0 + h / 2, "Burn-in", ha="center", va="center")
x = 15.0
ax.add_patch(Rectangle((x, y0), 1.6, h, facecolor="white", edgecolor="black", lw=0.8, hatch="////"))
x += 1.6 + 0.8
uw, gw = 3.4, 1.6
xr0 = x
for _ in range(6):
    x = block(x, y0, uw, gw, h, BLUE_FILL, ps.BLUE)
xr1 = x
x += 0.8
xc0 = x
for _ in range(3):
    x = block(x, y0, uw, gw, h, RED_FILL, ps.RED)
xc1 = x
x += 0.8
for _ in range(2):
    x = block(x, y0, uw, gw, h, "#f7dada", "#e7a0a0")
ax.text(x + 1.0, y0 + h / 2, r"$\cdots$", ha="left", va="center")
ax.annotate("", xy=(98.5, y0 - 1.2), xytext=(1, y0 - 1.2),
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=8))
ax.text(98.5, y0 - 2.6, "Time", ha="right", va="center")
# braces as plain labels above
ax.text(8, y0 + h + 1.6, r"Fit whitening, $\hat\theta$, $\hat q$", ha="center", va="bottom")
ax.text((xr0 + xr1) / 2, y0 + h + 1.6, r"Reference $R$: $K_R$ blocks", ha="center", va="bottom")
ax.text((xc0 + xc1) / 2, y0 + h + 1.6, r"Current $C$: $K_C$ blocks", ha="center", va="bottom")
# block length / gap marks under one reference block
bx = xr0
ax.plot([bx, bx + uw + gw], [y0 - 0.4, y0 - 0.4], color="black", lw=0.6)
ax.text(bx + (uw + gw) / 2, y0 - 2.6, r"$b$", ha="center", va="center")
ax.text(15.8, y0 - 2.6, r"$g$", ha="center", va="center")

# ---------------- test pipeline (bottom row) ----------------
yb, hb = 2.2, 7.6
boxes = [
    (2.0, 17.5, "Pool used blocks", r"of $R$ and $C$"),
    (22.5, 17.5, "Permute blocks", "random assignments"),
    (43.0, 17.5, "Kernel statistic", "max over kernels"),
    (63.5, 15.5, "Block p-value", r"reject if $\hat p\leq\alpha$"),
    (82.0, 16.0, "Alarm and reset", r"fresh $R$"),
]
edges = ["black", "black", "black", "black", ps.RED]
for (bx0, bw, t1, t2), ec in zip(boxes, edges):
    ax.add_patch(FancyBboxPatch((bx0, yb), bw, hb, boxstyle="round,pad=0.0,rounding_size=0.8",
                                facecolor="white", edgecolor=ec, lw=1.0 if ec == "black" else 1.3))
    ax.text(bx0 + bw / 2, yb + hb * 0.66, t1, ha="center", va="center")
    ax.text(bx0 + bw / 2, yb + hb * 0.28, t2, ha="center", va="center")
for (a, b) in zip(boxes[:-1], boxes[1:]):
    arrow(a[0] + a[1], yb + hb / 2, b[0], yb + hb / 2)
# link from timeline to pipeline
xm = xc0 - 0.4
ym = 13.2
ax.plot([xm, xm], [y0 - 3.6, ym], color="black", lw=0.9)
x1 = boxes[0][0] + boxes[0][1] / 2
ax.plot([x1, xm], [ym, ym], color="black", lw=0.9)
arrow(x1, ym, x1, yb + hb)

ps.save(fig, OUT)
print("saved", OUT)
