"""Pilot on the held-out (tuning) streams: window geometry counted in all
samples (default) or in used samples (geom_on_used).  Output: results/pilot/pilot_geom.csv"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import evaluate  # noqa: E402

VARS = {f"{g}_{n0}": dict(geom_on_used=(g == "used"), n0=n0, m0=n0 // 5)
        for g in ("all", "used") for n0 in (600, 1200)}


def one(args):
    v, spec = args
    X, _, drifts = load_stream("heldout", spec)
    d = DECK(arl0=20000.0, run_rule=1, pooled=False, burnin=VARS[v]["n0"], **VARS[v])  # DECK v1 settings  # geom_on_used set explicitly in VARS
    al = d.run(X, None, seed=int(spec["seed"]))
    return dict(var=v, **spec, b=d.b_, g=d.gap_, n=d.n_, m=d.m_, device=getattr(d, "device_", "cpu"),
                **evaluate(al, drifts, len(X), 1500))


if __name__ == "__main__":
    jobs = [(v, s) for v in VARS for s in stream_specs("heldout")]
    with Pool(int(os.environ.get("NW", 3))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "pilot", "pilot_geom.csv"), index=False)
    print(df.groupby(["var", "kind", "psi"]).f1.mean().unstack(["kind", "psi"]).round(3).to_string())
    print(df.groupby("var")[["f1", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
