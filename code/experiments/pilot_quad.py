"""Pilot: does adding a quadratic kernel to the aggregated statistic help?
DECK-noquad vs DECK-quad at A = 20000 on AR(1) streams (phi 0, 0.5, 0.9) and
on the held-out tuning streams (UWave, Yoga).  Output: results/pilot/pilot_quad.txt"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, build, RES, stream_specs  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

DETS = ["DECK-noquad", "DECK-quad"]


def one(args):
    det, bench, spec = args
    X, _, drifts = load_stream(bench, spec)
    al = build(det, {"arl0": 20000.0}).run(X, None, seed=int(spec["seed"]))
    tol = 2000 if bench == "ar" else 1500
    m = evaluate(al, drifts, len(X), tol) if drifts else null_summary(al, len(X))
    return dict(det=det, bench=bench, **spec, **m)


if __name__ == "__main__":
    jobs = []
    for d in DETS:
        for phi in [0.0, 0.5, 0.9]:
            for k in ["null", "mean", "cov"]:
                for s in range(5):
                    jobs.append((d, "ar", dict(stream=f"AR{phi}", kind=k, psi=phi, seed=s)))
        for spec in stream_specs("heldout"):
            jobs.append((d, "heldout", spec))
    with Pool(int(os.environ.get("NW", 12))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    out = []
    ar = df[df.bench == "ar"]
    for m in ["f1", "recall", "precision", "median_delay"]:
        out.append(f"== AR {m}\n" + ar[ar.kind != "null"].groupby(["det", "kind", "psi"])[m].mean().unstack().round(3).to_string())
    out.append("== AR null fa/1000\n" + ar[ar.kind == "null"].groupby(["det", "psi"]).fa_per_1000.mean().unstack().round(3).to_string())
    ho = df[df.bench == "heldout"]
    for m in ["f1", "recall", "precision", "fa_per_1000", "median_delay"]:
        out.append(f"== heldout {m}\n" + ho.groupby(["det", "kind", "psi"])[m].mean().unstack().round(3).to_string())
    txt = "\n".join(out)
    open(os.path.join(RES, "pilot", "pilot_quad.txt"), "w").write(txt)
    print(txt)
