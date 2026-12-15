"""Result figures of the main paper.

fig_validity : (a) false alarms per 1,000 samples on null AR(1) streams versus
               phi; (b) F1 on AR(1) streams with drift versus phi.
fig_tradeoff : median delay versus false alarms across the target A, for
               phi = 0 and phi = 0.9 (two panels).
Usage: python figures/fig_results.py [validity] [tradeoff]
"""
import importlib.util
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
from experiments.analyze import load, RAW  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "paper_style", os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_style.py"))
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)
ps.apply()
PAPER = os.path.join(os.path.dirname(CODE), "paper")

STYLE = {"DECK": dict(color=ps.RED, lw=1.4, marker="o", ms=3.8, zorder=5),
         "WB-MMD": dict(color=ps.BLUE, lw=1.1, marker="s", ms=3.4, zorder=4),
         "CTM": dict(color=ps.EXTRA[0], lw=1.1, marker="^", ms=3.6, zorder=3, ls=(0, (5, 1.5))),
         "Scan-B": dict(color=ps.EXTRA[1], lw=1.1, marker="v", ms=3.6, zorder=3, ls=(0, (1.5, 1.2))),
         "Raw-MMD": dict(color=ps.GRAY, lw=1.0, marker="D", ms=3.0, zorder=2, ls=(0, (3, 1, 1, 1)))}


def validity(dets=("DECK", "WB-MMD", "CTM", "Raw-MMD"), A=20000.0):
    df = load("ar", "default")
    df = df[df.det.isin(dets)]
    nul = df[df.kind == "null"].groupby(["det", "psi"]).fa_per_1000.mean().unstack()
    f1 = df[df.kind != "null"].groupby(["det", "psi"]).f1.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))
    phis = list(nul.columns)
    x = np.arange(len(phis))
    floor = 0.005
    axes[0].axhline(1000.0 / A, color=ps.GRAY, lw=1.4, ls=(0, (4, 2.5)), label="Target rate", zorder=1)
    for d in dets:
        axes[0].plot(x, np.maximum(nul.loc[d].values, floor), label=d, **STYLE[d])
        axes[1].plot(x, f1.loc[d].values, label=d, **STYLE[d])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("False alarms per 1,000 samples")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1.0)
    for i, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p:g}" for p in phis])
        ax.set_xlabel(r"AR coefficient $\phi$")
    ps.panel_title(axes[0], 0, "Null streams")
    ps.panel_title(axes[1], 1, "Streams with drift")
    fig.subplots_adjust(wspace=0.3)
    fig.subplots_adjust(bottom=0.3)
    ps.bottom_legend(fig, axes, y=0.11)
    ps.save(fig, os.path.join(PAPER, "fig_validity"))


def tradeoff(dets=("DECK", "WB-MMD", "Scan-B", "CTM")):
    rows = []
    for line in open(os.path.join(RAW, "tradeoff__grid.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r:
            continue
        m = evaluate(r["alarms"], r["drifts"], r["T"], r["tol"]) if r["drifts"] else null_summary(r["alarms"], r["T"])
        rows.append(dict(det=r["det"], A=r["params"]["arl0"], phi=r["psi"], kind=r["kind"], **m))
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))
    for i, phi in enumerate([0.0, 0.9]):
        ax = axes[i]
        sub = df[df.phi == phi]
        fa = sub[sub.kind == "null"].groupby(["det", "A"]).fa_per_1000.mean()
        dl = sub[sub.kind != "null"].groupby(["det", "A"]).median_delay.median()
        for d in dets:
            if d not in fa.index.get_level_values(0):
                continue
            xs = np.maximum(fa.loc[d].values, 0.005)
            ys = dl.loc[d].reindex(fa.loc[d].index).values
            ax.plot(xs, ys, label=d, **STYLE[d])
        ax.set_xscale("log")
        ax.set_xlabel("False alarms per 1,000 samples")
        ax.set_ylabel("Median delay (samples)")
        ps.panel_title(ax, i, rf"$\phi={phi:g}$")
    fig.subplots_adjust(wspace=0.3)
    fig.subplots_adjust(bottom=0.3)
    ps.bottom_legend(fig, axes, y=0.11)
    ps.save(fig, os.path.join(PAPER, "fig_tradeoff"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["validity", "tradeoff"]
    if "validity" in what:
        validity()
    if "tradeoff" in what:
        tradeoff()
