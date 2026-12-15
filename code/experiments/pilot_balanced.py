"""Held-out pilot (GPU): alarm rule under balanced windows.

The dependence switch (two rejections when g = 0) was selected with n0 = 1200, m0 = 240.
Balanced windows (ref_cur_ratio = 1) change the geometry, so the rule is re-checked here
on the held-out streams alone.  Output: results/pilot/pilot_balanced_heldout.csv
"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import evaluate  # noqa: E402
from deck import gpu  # noqa: E402

VARS = {}
for rule, rn in ((0, "switch"), (1, "single")):
    for n0, m0 in ((1000, 500), (1000, 1000), (1200, 600)):
        for A in (5000.0, 10000.0, 20000.0):
            VARS[f"{rn}_{n0}_{m0}_A{int(A)}"] = dict(arl0=A, n0=n0, m0=m0, ref_cur_ratio=1, run_rule=rule)


def one(args):
    v, spec = args
    X, _, drifts = load_stream("heldout", spec)
    d = DECK(**VARS[v])
    al = d.run(X, None, seed=int(spec["seed"]))
    return dict(var=v, **spec, b=d.b_, g=d.gap_, n=d.n_, m=d.m_, alpha=d.alpha_, r=d.r_,
                device=getattr(d, "device_", "cpu"), **evaluate(al, drifts, len(X), 1500))


if __name__ == "__main__":
    gpu.device()
    vs = sys.argv[1:] or list(VARS)
    jobs = [(v, s) for v in vs for s in stream_specs("heldout")]
    with Pool(int(os.environ.get("NW", 10))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "pilot", "pilot_balanced_heldout.csv"), index=False)
    s = df.groupby("var")[["f1", "recall", "fa_per_1000", "median_delay"]].mean().round(3)
    print(s.sort_values("f1", ascending=False).to_string())
    print(df.groupby(["var", "psi"]).f1.mean().unstack().round(3).sort_values(0.0, ascending=False).to_string())
