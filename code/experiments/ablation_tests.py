"""Paired tests behind the ablation study (EQ-4) and the secondary studies.

1. DECK against each of its eleven variants: two-sided Wilcoxon signed-rank test (zero_method "zsplit")
   with Holm's correction over the eleven variants within each set of streams (confirmation and
   semi-synthetic streams, overall and per psi; native).
2. Trade-off study: false alarms, F1 and median delay by target and phi for every detector.
3. Encoder study: Holm-corrected p-values of each feature map against raw features.
4. The seven label-based detectors against DECK on the native streams.

Output: a printed report and results/summary_ablation_tests.json.  CPU bookkeeping on loaded records.

Usage (from code/): python experiments/ablation_tests.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.analyze import load, rank_table, RES  # noqa: E402

ABL = ["DECK", "DECK-v5", "DECK-u1", "DECK-2reg", "DECK-nostats", "DECK-1k", "DECK-iid", "DECK-pw", "DECK-single",
       "DECK-v3", "DECK-v2", "DECK-v1"]
SUP = ["DDM", "EDDM", "ADWIN", "HDDM-A", "HDDM-W", "PH", "STEPD"]
OUT = {}


def holm(pv):
    order = sorted(pv, key=pv.get)
    adj, run = {}, 0.0
    for i, c in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[c]))
        adj[c] = run
    return adj


def run(name, df, dets=ABL):
    df = df[df.det.isin(dets)].copy()
    df["psi"] = df["psi"].astype(float).fillna(-1.0)
    piv, rk, fr, t = rank_table(df, "f1", "DECK")
    means = df.groupby("det").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), delay=("median_delay", "median"),
                                  prec=("precision", "mean"))
    print(f"== {name}: {len(piv)} realizations; DECK F1 {means.f1['DECK']:.3f}, FA {means.fa['DECK']:.3f}, "
          f"delay {means.delay['DECK']:.0f}")
    OUT[name] = {}
    for k in dets[1:]:
        if k in t:
            v = t[k]
            OUT[name][k] = dict(f1=float(means.f1[k]), fa=float(means.fa[k]), delay=float(means.delay[k]),
                                wins=v["wins"], ties=v["ties"], losses=v["losses"], p=float(v["p"]), p_holm=float(v["p_holm"]))
            print(f"  {k:13s} F1 {means.f1[k]:.3f} FA {means.fa[k]:.3f} delay {means.delay[k]:5.0f} prec {means.prec[k]:.3f}"
                  f"  DECK W/T/L {v['wins']}/{v['ties']}/{v['losses']}  p {v['p']:.4g}  p_holm {v['p_holm']:.4g}")


for b in ("conf", "usp"):
    d = load(b, "tuned")
    run(f"{b} all", d)
    for psi in (0.0, 0.9):
        run(f"{b} psi={psi}", d[d.psi == psi])
for b in ("native",):
    d = load(b, "tuned")
    run(b, d)
    run(f"{b} label-based", d, ["DECK"] + SUP)

# AR(1) streams with drift at the common target
a = load("ar", "default")
a = a[a.det.isin(ABL) & (a.kind != "null")]
run("ar drift", a)

# ---- trade-off -------------------------------------------------------------------------------
tr = load("tradeoff", "grid")
tr["A"] = tr.params.map(lambda p: json.loads(p)["arl0"] if isinstance(p, str) else p["arl0"])
print("== trade-off (AR(1), five seeds): FA/1k on null streams | F1 and median delay on drift streams")
OUT["tradeoff"] = {}
for det in sorted(tr.det.unique()):
    for phi in sorted(tr.psi.unique()):
        cells = []
        for A in sorted(tr.A.unique()):
            g = tr[(tr.det == det) & (tr.psi == phi) & (tr.A == A)]
            nul, dr = g[g.kind == "null"], g[g.kind != "null"]
            if len(nul) == 0:
                continue
            OUT["tradeoff"][f"{det}|{phi:g}|{A:g}"] = dict(fa=float(nul.fa_per_1000.mean()), f1=float(dr.f1.mean()),
                                                           delay=float(dr.median_delay.median()))
            cells.append(f"A={A:g}: {nul.fa_per_1000.mean():.3f} | {dr.f1.mean():.2f} {dr.median_delay.median():.0f}")
        print(f"  {det:10s} phi={phi:g}  " + "   ".join(cells))

# ---- encoder ---------------------------------------------------------------------------------
enc = load("enc", "tuned")
enc = enc[enc.det.str.startswith("DECK@")]
key = ["stream", "kind", "psi", "seed"]
raw = enc[enc.det == "DECK@raw"].set_index(key).f1
pv = {}
for d in sorted(enc.det.unique()):
    if d == "DECK@raw":
        continue
    x = enc[enc.det == d].set_index(key).f1
    j = raw.to_frame("raw").join(x.to_frame("x"), how="inner")
    pv[d] = float(stats.wilcoxon(j["x"], j["raw"], zero_method="zsplit").pvalue)
adj = holm(pv)
g = enc.groupby("det").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"))
print("== encoder study against raw features")
OUT["encoder"] = {}
for d in pv:
    OUT["encoder"][d] = dict(f1=float(g.f1[d]), fa=float(g.fa[d]), p=pv[d], p_holm=adj[d])
    print(f"  {d:12s} F1 {g.f1[d]:.3f} (raw {g.f1['DECK@raw']:.3f}) FA {g.fa[d]:.3f}  p {pv[d]:.3f}  p_holm {adj[d]:.3f}")
print(f"  FA range {g.fa.min():.3f}-{g.fa.max():.3f}; F1 range {g.f1.min():.3f}-{g.f1.max():.3f}")

json.dump(OUT, open(os.path.join(RES, "summary_ablation_tests.json"), "w"), indent=1)
print("wrote results/summary_ablation_tests.json")
