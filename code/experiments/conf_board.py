"""Board of the confirmation benchmark (bench "conf": eight UCR datasets that no earlier stage read,
wide random spacing of the changes, every detector frozen, scored once).

DECK against the 14 main baselines: mean F1, precision, recall, median delay, false alarms per 1,000
samples, average rank, wins/ties/losses and the Wilcoxon signed-rank p-value with Holm's correction
over the 14 comparisons.  Also shown, outside the ranking: the data-blind Clock, the other label-based
detectors and the DECK configuration of the fourth test look (level 0.5 in the dependent regimes).
Two timer diagnostics for windowed detectors with recorded (n, m): the share of alarms raised at the
first test after a restart and the F1 of a timer with the detector's own period.
CPU bookkeeping on small index arrays.

Usage (from code/): python experiments/conf_board.py [bench] [out.txt]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
BENCH = sys.argv[1] if len(sys.argv) > 1 else "conf"
MAIN14 = ["WB-MMD", "Raw-MMD", "KSWIN", "QuantTree", "EI-kMeans", "Scan-B", "QT-EWMA", "DriftLens", "CTM",
          "NEWMA", "FoMED-TKDE", "HDDM-W", "ADWIN", "HDDM-A"]
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def key(r):
    return (r["stream"], r["kind"], json.dumps(r["psi"]), int(r["seed"]))


recs = {}
for ln in open(os.path.join(RES, "raw", f"{BENCH}__tuned.jsonl"), encoding="utf-8"):
    r = json.loads(ln)
    if "error" in r or r.get("skipped"):
        continue
    recs.setdefault(r["det"], {})[key(r)] = r
fz = os.path.join(RES, "devloop", f"r5_{BENCH}_frozen.jsonl")
if os.path.exists(fz):
    for ln in open(fz, encoding="utf-8"):
        r = json.loads(ln)
        if "error" not in r and r.get("bench") == BENCH:
            recs.setdefault("DECK (look 4)", {})[key(r)] = r

keys = sorted(recs["DECK"])
rows = {}
for det, d in recs.items():
    miss = [k for k in keys if k not in d]
    if miss:
        out(f"!! {det}: {len(miss)} of {len(keys)} realizations missing, left out")
        continue
    ev = [evaluate(d[k]["alarms"], d[k]["drifts"], d[k]["T"], d[k]["tol"]) for k in keys]
    first = own = np.nan
    fs, os_ = [], []
    for k in keys:
        r = d[k]
        n, m = r.get("n"), r.get("m")
        a = np.sort(np.asarray(r["alarms"], dtype=np.int64))
        if n and m:
            if a.size > 1:
                fs.append(float(np.mean(np.round((np.diff(a) - n) / m) <= 1)))
            P = int(n + m)
            os_.append(evaluate(np.arange(1200 + P - 1, r["T"], P), r["drifts"], r["T"], r["tol"])["f1"])
    rows[det] = dict(ev=ev, f1=np.array([e["f1"] for e in ev]), first=np.mean(fs) if fs else np.nan,
                     own=np.mean(os_) if os_ else np.nan)

psi = np.array([json.loads(k[2]) for k in keys], dtype=float)
ranked = ["DECK"] + [d for d in MAIN14 if d in rows]
F = np.vstack([rows[d]["f1"] for d in ranked])
rk = np.vstack([rankdata(-F[:, j], method="average") for j in range(F.shape[1])]).T.mean(1)
rank = dict(zip(ranked, rk))
pv = {}
for d in ranked[1:]:
    diff = rows["DECK"]["f1"] - rows[d]["f1"]
    pv[d] = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)
order = sorted(pv, key=pv.get)
holm, run = {}, 0.0
for i, d in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * pv[d]))
    holm[d] = run

out(f"== {BENCH}: {len(keys)} realizations; DECK against {len(ranked) - 1} main baselines")
out(f"{'detector':16s}{'F1':>7s}{'psi=0':>7s}{'psi=.9':>7s}{'prec':>6s}{'rec':>6s}{'delay':>7s}{'FA/1k':>7s}{'rank':>6s}"
    f"{'W/T/L':>10s}{'p_holm':>9s}{'first':>7s}{'own timer':>10s}")


def line(det, in_rank):
    R = rows[det]
    e = R["ev"]
    f = lambda q: np.nanmean([x[q] for x in e])
    s = (f"{det:16s}{R['f1'].mean():7.3f}{R['f1'][psi == 0].mean():7.3f}{R['f1'][psi > 0].mean():7.3f}"
         f"{f('precision'):6.2f}{f('recall'):6.2f}{np.nanmedian([x['median_delay'] for x in e]):7.0f}{f('fa_per_1000'):7.3f}")
    s += f"{rank[det]:6.2f}" if in_rank else f"{'--':>6s}"
    if det != "DECK":
        d = rows["DECK"]["f1"] - R["f1"]
        s += f"{f'{int((d > 1e-9).sum())}/{int((np.abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}':>10s}"
        s += f"{holm[det]:9.2g}" if det in holm else f"{'--':>9s}"
    else:
        s += f"{'':>10s}{'':>9s}"
    s += f"{R['first']:7.2f}{R['own']:10.3f}" if np.isfinite(R["first"]) else ""
    return s


for det in sorted(ranked, key=lambda d: -rows[d]["f1"].mean()):
    out(line(det, True))
out("-- outside the ranking")
for det in sorted([d for d in rows if d not in ranked], key=lambda d: -rows[d]["f1"].mean()):
    out(line(det, False))
better = [d for d in ranked[1:] if holm[d] < 0.05 and rows["DECK"]["f1"].mean() > rows[d]["f1"].mean()]
worse = [d for d in ranked[1:] if holm[d] < 0.05 and rows["DECK"]["f1"].mean() < rows[d]["f1"].mean()]
out(f"DECK statistically better than {len(better)} of {len(ranked) - 1}, worse than {len(worse)} {worse}, "
    f"no difference detected for {[d for d in ranked[1:] if d not in better and d not in worse]}")
D = recs["DECK"]
reg = pd.Series([int(D[k]["branch"]) for k in keys]).value_counts().to_dict()
out(f"DECK regimes on these streams: {reg}; false alarms per 1,000 by regime: " +
    ", ".join(f"{g}: {np.mean([e['fa_per_1000'] for e, k in zip(rows['DECK']['ev'], keys) if int(D[k]['branch']) == g]):.3f}" for g in sorted(reg)))
if len(sys.argv) > 2:
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(lines) + "\n")
