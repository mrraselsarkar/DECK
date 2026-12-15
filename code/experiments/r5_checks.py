"""Design checks of the corrected DECK (genuine level and a used part of three gap lengths in the
dependent regimes) on development data alone: AR(1) development streams (false alarms on the null
streams, F1 on the drift streams) and the held-out, dev2 and devnat sets against the frozen DECK of
the fourth test look and the tuned WB-MMD.  CPU bookkeeping on small index arrays.

Usage (from code/): python experiments/r5_checks.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate, null_summary  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
WB = {"arl0": 20000.0, "l": "auto", "m0": 400, "n0": 1000}


def read(fn, bench=None, det=None):
    out = []
    for line in open(os.path.join(RES, fn), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or (bench and r.get("bench") != bench) or (det and r.get("det") != det):
            continue
        out.append(r)
    return out


def key(r):
    return (r["stream"], r["kind"], json.dumps(r["psi"]), r["seed"])


def prm(r):
    return r["params"] if isinstance(r["params"], dict) else json.loads(r["params"])


def pval(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)


# ---- AR(1) development streams at the common target A = 20,000 (0.05 false alarms per 1,000) ----
src = {"DECK new": read("devloop/r5_ardev.jsonl", "ardev"),
       "DECK frozen": read("devloop/ref.jsonl", "ardev", "DECK"),
       "WB-MMD": read("devloop/ref.jsonl", "ardev", "WB-MMD")}
print("AR(1) development streams, seeds 50-54, common target 20,000")
print(f"{'phi':>5s} | " + " | ".join(f"{n + ': null FA/1k, F1':>30s}" for n in src))
phis = sorted({r["psi"] for r in src["DECK new"]})
for phi in phis:
    cells = []
    for n, rows in src.items():
        nul = [null_summary(r["alarms"], r["T"])["fa_per_1000"] for r in rows if r["psi"] == phi and r["kind"] == "null"]
        f1 = [evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])["f1"] for r in rows if r["psi"] == phi and r["kind"] != "null"]
        cells.append(f"{np.mean(nul):14.3f} {np.mean(f1):15.3f}" if nul and f1 else f"{'--':>30s}")
    print(f"{phi:5.2f} | " + " | ".join(cells))
new = src["DECK new"]
geo = sorted({(r["psi"], int(r["branch"]), int(r["n"]), int(r["m"]), int(r["b"]), int(r["gap"]), round(r["alpha"], 4)) for r in new})
print("   new DECK (phi, regime, n, m, b, gap, level), first of each phi:")
seen = set()
for g in geo:
    if g[0] not in seen:
        seen.add(g[0])
        print("     ", g)

# ---- held-out, dev2 and devnat ----
for bench, wbfile in (("heldout", "raw/heldout__grid.jsonl"), ("dev2", "raw/dev2__top.jsonl"), ("devnat", "devloop/ref.jsonl")):
    N = {key(r): r for r in read("devloop/r5_new.jsonl", bench)}
    F = {key(r): r for r in read("devloop/r3_frozen.jsonl", bench)}
    W = {key(r): r for r in read(wbfile, bench, "WB-MMD") if all(prm(r).get(k) == v for k, v in WB.items())}
    ks = sorted(set(N) & set(F) & set(W))
    print(f"\n== {bench}: {len(ks)} realizations (narrow spacing: a timer can score here)")
    for regs, lab in (((0,), "regime 0"), ((1, 2), "regimes 1-2"), ((0, 1, 2), "all")):
        kk = [k for k in ks if int(F[k]["branch"]) in regs]
        if not kk:
            continue
        ev = lambda S: [evaluate(S[k]["alarms"], S[k]["drifts"], S[k]["T"], S[k]["tol"]) for k in kk]
        en, ef, ew = ev(N), ev(F), ev(W)
        f = lambda e, q: np.nanmean([x[q] for x in e])
        fn, fw = [x["f1"] for x in en], [x["f1"] for x in ew]
        w = sum(a > b + 1e-9 for a, b in zip(fn, fw))
        l = sum(a < b - 1e-9 for a, b in zip(fn, fw))
        print(f"  {lab:12s} n={len(kk):3d} | new F1 {f(en,'f1'):.3f} FA {f(en,'fa_per_1000'):.3f} | frozen F1 {f(ef,'f1'):.3f} "
              f"FA {f(ef,'fa_per_1000'):.3f} | WB-MMD F1 {f(ew,'f1'):.3f} FA {f(ew,'fa_per_1000'):.3f} | "
              f"new vs WB W/T/L {w}/{len(kk)-w-l}/{l} p={pval(fn, fw):.3f}")
