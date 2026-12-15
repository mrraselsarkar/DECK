"""Held-out pilot of further DECK variants (prewhitening, PCA projection, window size).
Output: results/pilot/pilot_variants_heldout.csv"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import evaluate  # noqa: E402

# DECK v1 settings (single-window rule, burn-in = n0): these design-stage pilots predate DECK v2
BASE = dict(arl0=20000.0, n0=1200, m0=240, run_rule=1, burnin=1200, pooled=False)
VARS = {
    "base": {},
    "prewhiten": dict(prewhiten=True),
    "pca32": dict(encoder="pca:32"),
    "pca10": dict(encoder="pca:10"),
    "m120": dict(m0=120),
    "prewhiten_pca32": dict(prewhiten=True, encoder="pca:32"),
    "run2": dict(run_rule=2),
    "run3": dict(run_rule=3),
    "run2_m120": dict(run_rule=2, m0=120),
    "run2_100k": dict(run_rule=2, arl0=100000.0),
    "v2": dict(run_rule=0, burnin=1200),
    "v2_pooled": dict(run_rule=0, burnin=1200, pooled=True),
}


def one(args):
    v, spec = args
    X, _, drifts = load_stream("heldout", spec)
    d = DECK(**{**BASE, **VARS[v]})
    al = d.run(X, None, seed=int(spec["seed"]))
    return dict(var=v, **spec, b=d.b_, g=d.gap_, n=d.n_, m=d.m_, alpha=d.alpha_, device=getattr(d, "device_", "cpu"),
                **evaluate(al, drifts, len(X), 1500))


if __name__ == "__main__":
    vs = sys.argv[1:] or list(VARS)
    jobs = [(v, s) for v in vs for s in stream_specs("heldout")]
    with Pool(int(os.environ.get("NW", 19))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    path = os.path.join(RES, "pilot", "pilot_variants_heldout.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old["var"].isin(df["var"].unique())], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(df.groupby(["var", "psi"])[["f1", "precision", "recall", "fa_per_1000", "median_delay", "g"]].mean().round(3).to_string())
    print(df.groupby("var")[["f1", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
