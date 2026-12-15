"""Board of the wide-spacing design check (development data alone, bench "devwide").

Rows: the frozen DECK of the fourth test look (level 0.5 in the dependent regimes), the candidate
with a genuine level there (target 20,000, used part of three gap lengths), the tuned WB-MMD and
the data-blind Clock.  Columns: F1, precision, recall, false alarms per 1,000 samples, delay, and
two timer diagnostics: the share of alarms raised at the first test after a restart, and the F1 of
a timer with the detector's own restart period (n + m).  CPU bookkeeping on small index arrays.

Usage (from code/): python experiments/r5_board.py [tag] [bench]
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "devloop")
TAG = sys.argv[1] if len(sys.argv) > 1 else "r5_devwide"
BENCH = sys.argv[2] if len(sys.argv) > 2 else "devwide"


def key(r):
    return (r["stream"], r["kind"], json.dumps(r["psi"]), r["seed"])


def read(fn):
    out = []
    for line in open(os.path.join(OUT, fn), encoding="utf-8"):
        r = json.loads(line)
        if "error" not in r and r.get("bench") == BENCH:
            out.append(r)
    return out


def label(p):
    if p.get("dep", {}).get("arl0") == 2000.0 and p.get("r_used", 1.0) == 1.0:
        return "DECK frozen"
    return f"DECK u{p.get('r_used', 1.0):g} A{p['dep']['arl0']:g}"


runs = {}
for r in read(f"{TAG}.jsonl"):
    runs.setdefault(label(r["params"]), {})[key(r)] = r
for r in read("ref.jsonl"):
    runs.setdefault(r["det"], {})[key(r)] = r
base = runs.get("DECK frozen", {})
common = set.intersection(*[set(v) for v in runs.values()]) if runs else set()
print(f"{BENCH}: " + ", ".join(f"{k} {len(v)}" for k, v in runs.items()) + f"; common {len(common)}")


def diag(r):
    a = np.sort(np.asarray(r["alarms"], dtype=np.int64))
    e = evaluate(a, r["drifts"], r["T"], r["tol"])
    n, m = r.get("n"), r.get("m")
    first = own = np.nan
    if n and m and a.size > 1:
        first = float(np.mean(np.round((np.diff(a) - n) / m) <= 1))
    if n and m:
        P = int(n + m)
        own = evaluate(np.arange(1200 + P - 1, r["T"], P), r["drifts"], r["T"], r["tol"])["f1"]
    return e, first, own


def pval(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)


for regs, lab in (((0,), "regime 0"), ((1, 2), "regimes 1-2"), ((0, 1, 2), "all")):
    ks = sorted(k for k in common if int(base[k]["branch"]) in regs)
    if not ks:
        continue
    print(f"\n== {lab}: {len(ks)} realizations")
    print(f"{'detector':18s}{'F1':>7s}{'prec':>6s}{'rec':>6s}{'FA/1k':>7s}{'delay':>7s}{'first-test':>11s}{'own timer':>10s}"
          f"{'vs WB W/T/L':>13s}{'p':>7s}{'vs frozen':>11s}{'p':>7s}")
    f1 = {}
    rows = {}
    for name, v in runs.items():
        d = [diag(v[k]) for k in ks]
        f1[name] = [x[0]["f1"] for x in d]
        rows[name] = d
    for name, d in rows.items():
        e = [x[0] for x in d]
        wtl = lambda a, b: f"{sum(x > y + 1e-9 for x, y in zip(a, b))}/{sum(abs(x - y) <= 1e-9 for x, y in zip(a, b))}/{sum(x < y - 1e-9 for x, y in zip(a, b))}"
        fw, ff = f1.get("WB-MMD"), f1.get("DECK frozen")
        print(f"{name:18s}{np.mean(f1[name]):7.3f}{np.mean([x['precision'] for x in e]):6.2f}"
              f"{np.mean([x['recall'] for x in e]):6.2f}{np.mean([x['fa_per_1000'] for x in e]):7.3f}"
              f"{np.nanmedian([x['median_delay'] for x in e]):7.0f}"
              f"{np.nanmean([x[1] for x in d]) if np.isfinite([x[1] for x in d]).any() else float('nan'):11.2f}"
              f"{np.nanmean([x[2] for x in d]) if np.isfinite([x[2] for x in d]).any() else float('nan'):10.3f}"
              + (f"{wtl(f1[name], fw):>13s}{pval(f1[name], fw):7.3f}" if fw else "")
              + (f"{wtl(f1[name], ff):>11s}{pval(f1[name], ff):7.3f}" if ff else ""))
