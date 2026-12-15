"""Wide-gap check on native-order development streams (bench "devnatwide").  Development data alone.

Question: on streams in recorded order the test benchmark "native" has gaps of 3,000 to 5,000 samples
between drifts, and a data-blind clock scores as high as the best detectors there.  Does the ranking
change when the gaps are uniform on 2,000 to 12,000, so that no timer can score well?

Streams: the seven native-order development sources of experiments/dev.py (none belongs to a test
benchmark), four fresh seeds, segments of up to 60,000 samples, drifts injected as on the native
test streams.  Every detector runs with its frozen configuration of results/tuned.json.

Usage (from code/, with a Python that has river for the label-based detectors):
  python experiments/devnatwide.py gen
  python experiments/devnatwide.py run [--workers 3] [--dets A,B,...]
  python experiments/devnatwide.py board

Records: results/devloop/devnatwide.jsonl.  The detectors run on the GPU as in bench.py.
CPU parts: stream loading, the injection of the drifts and the bookkeeping of the board.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402
from experiments import devloop as L  # noqa: E402
from deck.metrics import evaluate  # noqa: E402

BENCH, TAG = "devnatwide", "devnatwide"
DETS = ["DECK", "DECK-v5", "DECK-v3", "Clock"] + L.MAIN14
PERIODS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 7000, 8000, 10000, 12000]


def gen():
    for spec in B.stream_specs(BENCH):
        X, y, d = B.load_stream(BENCH, spec)
        gaps = np.diff(d)
        print(f"{spec['stream']:14s} seed {spec['seed']}  T={len(X):6d} D={X.shape[1]:3d} drifts={len(d):2d} "
              f"gaps {gaps.min() if gaps.size else 0}-{gaps.max() if gaps.size else 0}", flush=True)


def run(dets, workers):
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    for d in dets:
        L.run(TAG, d, [B.tuned_params(d, tuned)], [BENCH], workers, det=d)


def key(r):
    return (r["stream"], int(r["seed"]))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run_max = 0.0
    for i, j in enumerate(order):
        run_max = max(run_max, min(1.0, (len(p) - i) * p[j]))
        out[j] = run_max
    return out


def board():
    runs = {}
    for line in open(os.path.join(L.OUT, f"{TAG}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or "skipped" in r or r.get("bench") != BENCH:
            continue
        runs.setdefault(r["det"], {})[key(r)] = r
    ks = sorted(set.intersection(*[set(v) for v in runs.values()]))
    print(f"{BENCH}: {len(ks)} realizations common to {len(runs)} detectors "
          f"({', '.join(f'{d} {len(v)}' for d, v in runs.items() if len(v) != len(ks)) or 'all complete'})")
    ev = {d: [evaluate(v[k]["alarms"], v[k]["drifts"], v[k]["T"], v[k]["tol"]) for k in ks] for d, v in runs.items()}
    f1 = {d: np.array([e["f1"] for e in x]) for d, x in ev.items()}
    main = [d for d in ["DECK"] + L.MAIN14 if d in f1]
    M = np.array([f1[d] for d in main])
    rank = {d: r for d, r in zip(main, stats.rankdata(-M, axis=0).mean(1))}
    comp = [d for d in main if d != "DECK"]
    pv = []
    for d in comp:
        diff = f1["DECK"] - f1[d]
        pv.append(1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff, zero_method="zsplit").pvalue))
    ph = dict(zip(comp, holm(pv)))
    praw = dict(zip(comp, pv))
    # best data-blind timer on these very streams (period chosen with knowledge of the result: an upper bound)
    any_run = next(iter(runs.values()))
    timer = {P: np.mean([evaluate(np.arange(1200 + P - 1, any_run[k]["T"], P), any_run[k]["drifts"],
                                  any_run[k]["T"], any_run[k]["tol"])["f1"] for k in ks]) for P in PERIODS}
    bestP = max(timer, key=timer.get)
    nd = sum(len(any_run[k]["drifts"]) for k in ks)
    print(f"{nd} injected drifts in {sum(any_run[k]['T'] for k in ks):,} samples; tolerance {B.TOL[BENCH]}")
    print(f"best data-blind timer: F1 {timer[bestP]:.3f} at period {bestP} "
          f"(period 2,000: {timer[2000]:.3f}, 4,000: {timer[4000]:.3f}, 7,000: {timer[7000]:.3f})\n")
    hdr = (f"{'detector':12s}{'F1':>7s}{'prec':>6s}{'rec':>6s}{'delay':>7s}{'FA/1k':>7s}{'alarms':>7s}{'hits':>6s}"
           f"{'rank':>6s}{'DECK W/T/L':>12s}{'p':>8s}{'p_holm':>8s}")
    print(hdr)

    def row(d):
        e = ev[d]
        s = (f"{d:12s}{f1[d].mean():7.3f}{np.mean([x['precision'] for x in e]):6.2f}"
             f"{np.mean([x['recall'] for x in e]):6.2f}{np.nanmedian([x['median_delay'] for x in e]):7.0f}"
             f"{np.mean([x['fa_per_1000'] for x in e]):7.3f}{sum(x['n_alarms'] for x in e):7d}"
             f"{sum(x['detected'] for x in e):6d}")
        s += f"{rank[d]:6.2f}" if d in rank else f"{'--':>6s}"
        if d != "DECK":
            a, b = f1["DECK"], f1[d]
            s += f"{f'{int((a > b + 1e-9).sum())}/{int((np.abs(a - b) <= 1e-9).sum())}/{int((a < b - 1e-9).sum())}':>12s}"
            if d in ph:
                s += f"{praw[d]:8.4f}{ph[d]:8.4f}"
        return s

    for d in sorted(main, key=lambda d: -f1[d].mean()):
        print(row(d))
    print("-- outside the ranking")
    for d in [d for d in f1 if d not in main]:
        print(row(d))
    better = [d for d in comp if ph[d] < 0.05 and f1["DECK"].mean() > f1[d].mean()]
    worse = [d for d in comp if ph[d] < 0.05 and f1["DECK"].mean() < f1[d].mean()]
    print(f"\nDECK statistically better than {len(better)} of {len(comp)}, worse than {len(worse)} {worse}, "
          f"no difference detected for {[d for d in comp if ph[d] >= 0.05]}")
    reg = {}
    for k in ks:
        b = runs["DECK"][k].get("branch")
        reg[b] = reg.get(b, 0) + 1
    print(f"DECK regimes on these streams: {reg}")
    print("\nper source (mean F1 over the seeds)")
    names = sorted({k[0] for k in ks})
    show = [d for d in ["DECK", "DECK-v5", "WB-MMD", "Raw-MMD", "QT-EWMA", "QuantTree", "Clock"] if d in f1]
    print(f"{'source':14s}" + "".join(f"{d:>10s}" for d in show) + f"{'drifts':>8s}{'regime':>8s}")
    for n in names:
        idx = [i for i, k in enumerate(ks) if k[0] == n]
        print(f"{n:14s}" + "".join(f"{f1[d][idx].mean():10.3f}" for d in show)
              + f"{sum(len(any_run[ks[i]]['drifts']) for i in idx):8d}"
              + f"{'/'.join(sorted({str(runs['DECK'][ks[i]].get('branch')) for i in idx})):>8s}")
    out = dict(n=len(ks), drifts=nd, timer={str(P): float(v) for P, v in timer.items()},
               detectors={d: dict(f1=float(f1[d].mean()), precision=float(np.mean([x["precision"] for x in ev[d]])),
                                  recall=float(np.mean([x["recall"] for x in ev[d]])),
                                  fa_per_1000=float(np.mean([x["fa_per_1000"] for x in ev[d]])),
                                  rank=float(rank[d]) if d in rank else None,
                                  p=praw.get(d), p_holm=float(ph[d]) if d in ph else None) for d in f1})
    json.dump(out, open(os.path.join(B.RES, "summary_devnatwide.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "run", "board"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dets", default="")
    a = ap.parse_args()
    if a.cmd == "gen":
        gen()
    elif a.cmd == "run":
        run([d for d in a.dets.split(",") if d] or DETS, a.workers)
    else:
        board()
