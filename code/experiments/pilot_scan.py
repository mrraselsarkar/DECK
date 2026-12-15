"""Pilot of the multi-scale scan (DECKScan) on the held-out (tuning) streams.
Output: results/pilot/pilot_scan_heldout.csv"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES  # noqa: E402
from deck.core import DECKScan  # noqa: E402
from deck.metrics import evaluate  # noqa: E402

VARS = {
    "S1_20k_1200_240_K4": dict(arl0=20000.0, n0=1200, m0=240, K=4),
    "S2_20k_1200_120_K8": dict(arl0=20000.0, n0=1200, m0=120, K=8),
    "S3_20k_2400_240_K8": dict(arl0=20000.0, n0=2400, m0=240, K=8),
    "S4_100k_1200_120_K8": dict(arl0=100000.0, n0=1200, m0=120, K=8),
    "S5_5k_1200_120_K8": dict(arl0=5000.0, n0=1200, m0=120, K=8),
    "S6_20k_600_60_K8": dict(arl0=20000.0, n0=600, m0=60, K=8),
    "F2_20k_1200_120_K8_fuse": dict(arl0=20000.0, n0=1200, m0=120, K=8, agg="fuse"),
    "F1_20k_1200_240_K4_fuse": dict(arl0=20000.0, n0=1200, m0=240, K=4, agg="fuse"),
}


def one(args):
    v, spec = args
    X, _, drifts = load_stream("heldout", spec)
    d = DECKScan(run_rule=1, pooled=False, burnin=VARS[v]["n0"], **VARS[v])  # DECK v1 settings
    al = d.run(X, None, seed=int(spec["seed"]))
    return dict(var=v, **spec, b=d.b_, g=d.gap_, n=d.n_, m=d.m_, alpha=d.alpha_,
                **evaluate(al, drifts, len(X), 1500))


if __name__ == "__main__":
    vs = sys.argv[1:] or list(VARS)
    jobs = [(v, s) for v in vs for s in stream_specs("heldout")]
    with Pool(int(os.environ.get("NW", 19))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    path = os.path.join(RES, "pilot", "pilot_scan_heldout.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old["var"].isin(df["var"].unique())], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(df.groupby(["var", "psi"])[["f1", "precision", "recall", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
    print(df.groupby("var")[["f1", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
