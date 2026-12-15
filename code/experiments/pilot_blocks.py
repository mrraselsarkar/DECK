"""Pilot on the held-out streams (tuning set) and AR nulls: gap constant c_g
and used fraction r (u = r g) of the block rule.  Output: results/pilot/pilot_blocks.txt"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

VARS = {"cg1.5_r1": dict(c_gap=1.5, r_used=1.0), "cg1.0_r1": dict(c_gap=1.0, r_used=1.0),
        "cg1.5_r2": dict(c_gap=1.5, r_used=2.0), "cg1.0_r2": dict(c_gap=1.0, r_used=2.0)}
# DECK v1 settings (single-window rule, burn-in = n0): these design-stage pilots predate DECK v2
BASE = dict(arl0=20000.0, n0=1200, m0=240, run_rule=1, burnin=1200, pooled=False)


def one(args):
    v, bench, spec = args
    X, _, drifts = load_stream(bench, spec)
    d = DECK(**BASE, **VARS[v])
    al = d.run(X, None, seed=int(spec["seed"]))
    tol = 2000 if bench == "ar" else 1500
    m = evaluate(al, drifts, len(X), tol) if drifts else null_summary(al, len(X))
    return dict(var=v, bench=bench, **spec, b=d.b_, g=d.gap_, device=getattr(d, "device_", "cpu"), **m)


if __name__ == "__main__":
    jobs = []
    for v in VARS:
        for spec in stream_specs("heldout"):
            jobs.append((v, "heldout", spec))
        for phi in (0.5, 0.9, 0.95):
            for s in range(5):
                jobs.append((v, "ar", dict(stream=f"AR{phi}", kind="null", psi=phi, seed=s)))
    with Pool(int(os.environ.get("NW", 4))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "pilot", "pilot_blocks.csv"), index=False)
    ho = df[df.bench == "heldout"]
    out = ["== heldout F1 by kind/psi", ho.groupby(["var", "kind", "psi"]).f1.mean().unstack(["kind", "psi"]).round(3).to_string(),
           "== heldout mean F1 / FA", ho.groupby("var")[["f1", "fa_per_1000"]].mean().round(3).to_string(),
           "== AR null FA/1000 (target 0.05)", df[df.bench == "ar"].groupby(["var", "psi"]).fa_per_1000.mean().unstack().round(3).to_string()]
    txt = "\n".join(out)
    open(os.path.join(RES, "pilot", "pilot_blocks.txt"), "w").write(txt)
    print(txt)
