"""Fig. 1: overview of DECK (timeline of blocks + test pipeline)."""
import importlib.util
import os

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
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


_MATH = MathTextParser("path")
PT = 30 / (2.02 * 72)   # data units per point on the y axis


def label(x, y, s, ha="center"):
    """Text on an exact baseline. Mathtext rounds the height of its box up to a whole point,
    which lifts a string with math by up to 1 pt; the lift is the y offset of its first glyph."""
    if "$" in s:
        y -= _MATH.parse(s, 72, FontProperties()).glyphs[0][-1] * PT
    ax.text(x, y, s, ha=ha, va="baseline")


# ---------------- timeline (top row) ----------------
y0, h = 19.0, 5.0
uw, gw = 4.2, 2.0   # used part and guard gap of one block
xg0 = 16.6 - gw     # the g samples skipped after the burn-in
ax.add_patch(Rectangle((1, y0), xg0 - 1, h, facecolor=GRAY_FILL, edgecolor="black", lw=0.8))
ax.text((1 + xg0) / 2, y0 + h / 2, "Burn-in", ha="center", va="center_baseline")
x = xg0
ax.add_patch(Rectangle((x, y0), gw, h, facecolor="white", edgecolor="black", lw=0.8, hatch="////"))
x += gw + 0.8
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
ax.add_patch(FancyArrowPatch((1, y0 - 1.2), (98.5, y0 - 1.2), arrowstyle="-|>", mutation_scale=8,
                             lw=0.8, color="black", shrinkA=0, shrinkB=0))
YL = y0 - 3.4        # one baseline for the labels under the time axis
label(98.5, YL, "Time", ha="right")
# plain labels above the windows, on one baseline
YT = y0 + h + 1.9
label((1 + xg0 + gw) / 2, YT, r"Whitening, $g$, regime", ha="center")
label((xr0 + xr1) / 2, YT, r"Reference $R$: $K_R$ blocks", ha="center")
label((xc0 + xc1) / 2, YT, r"Current $C$: $K_C$ blocks", ha="center")
# marks for the gap after the burn-in and for one block length
ax.plot([xg0, xg0 + gw], [y0 - 0.4, y0 - 0.4], color="black", lw=0.6)
label(xg0 + gw / 2, YL, r"$g$", ha="center")
bx = xr0
ax.plot([bx, bx + uw + gw], [y0 - 0.4, y0 - 0.4], color="black", lw=0.6)
label(bx + (uw + gw) / 2, YL, r"$b$", ha="center")

# ---------------- test pipeline (bottom row) ----------------
yb, hb = 2.2, 7.6
texts = [
    ("Pool used blocks", r"of $R$ and $C$"),
    ("Permute blocks", "at random"),
    ("Kernel statistic", "max over kernels"),
    (r"Block $p$-value", r"reject if $\hat p\leq\alpha$"),
    ("Alarm rule", "and screen"),
    ("Alarm and reset", r"fresh $R$"),
]
# six equal boxes between the ends of the time axis, with equal arrows between them
BX0, BX1, GAP = 1.0, 98.5, 2.7
BW = (BX1 - BX0 - GAP * (len(texts) - 1)) / len(texts)
boxes = [(BX0 + i * (BW + GAP), BW, t1, t2) for i, (t1, t2) in enumerate(texts)]
edges = ["black"] * (len(texts) - 1) + [ps.RED]
for (bx0, bw, t1, t2), ec in zip(boxes, edges):
    ax.add_patch(FancyBboxPatch((bx0, yb), bw, hb, boxstyle="round,pad=0.0,rounding_size=0.8",
                                facecolor="white", edgecolor=ec, lw=1.0 if ec == "black" else 1.3))
    label(bx0 + bw / 2, yb + 4.65, t1, ha="center")   # shared baselines
    label(bx0 + bw / 2, yb + 1.75, t2, ha="center")
for (a, b) in zip(boxes[:-1], boxes[1:]):
    arrow(a[0] + a[1], yb + hb / 2, b[0], yb + hb / 2)
# link from timeline to pipeline: a bracket under R and C marks the samples of one test,
# and the arrow to the first box starts at the middle of the bracket
ybr, tick = 14.0, 0.7
ax.plot([xr0, xr0, xc1, xc1], [ybr + tick, ybr, ybr, ybr + tick], color="black", lw=0.9,
        solid_joinstyle="miter", solid_capstyle="butt")
xm = (xr0 + xc1) / 2
ym = 12.0
x1 = boxes[0][0] + boxes[0][1] / 2
ax.plot([xm, xm, x1], [ybr, ym, ym], color="black", lw=0.9, solid_joinstyle="miter",
        solid_capstyle="butt")
arrow(x1, ym, x1, yb + hb)

ps.save(fig, OUT)
print("saved", OUT)
