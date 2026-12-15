"""Pilot: effect of the target run length A on event-level F1 (AR streams).

Runs DECK and WB-MMD at A in {5000, 20000, 50000} on AR(1) streams with
phi in {0, 0.5, 0.9}, mean and cov drifts and the null, five seeds.
Output: results/pilot/pilot_arl.txt
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, build, RES  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

DETS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["DECK", "WB-MMD"]
AS = [5000.0, 20000.0, 50000.0]
PHIS = [0.0, 0.5, 0.9]


def one(args):
    det, A, phi, kind, seed = args
    spec = dict(stream=f"AR{phi}", kind=kind, psi=phi, seed=seed)
    X, _, drifts = load_stream("ar", spec)
    d = build(det, {"arl0": A})
    al = d.run(X, None, seed=seed)
    m = evaluate(al, drifts, len(X), 2000) if drifts else null_summary(al, len(X))
    return dict(det=det, A=A, phi=phi, kind=kind, seed=seed, **m)


if __name__ == "__main__":
    jobs = [(d, A, phi, k, s) for d in DETS for A in AS for phi in PHIS
            for k in ["null", "mean", "cov"] for s in range(5)]
    with Pool(int(os.environ.get("NW", 8))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    out = []
    for m in ["f1", "precision", "recall", "median_delay", "fa_per_1000"]:
        sub = df if m == "fa_per_1000" else df[df.kind != "null"]
        out.append(f"== {m}\n" + sub.groupby(["det", "kind", "A"])[m].mean().unstack("A").round(3).to_string()
                   if m != "fa_per_1000" else
                   f"== {m}\n" + sub.groupby(["det", "kind", "phi", "A"])[m].mean().unstack("A").round(3).to_string())
    txt = "\n".join(out)
    os.makedirs(os.path.join(RES, "pilot"), exist_ok=True)
    open(os.path.join(RES, "pilot", "pilot_arl.txt"), "w").write(txt)
    print(txt)
