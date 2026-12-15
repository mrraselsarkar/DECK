"""Pilot of the growing reference on the held-out (tuning) streams and on null AR(1)
streams with seeds that no reported study uses.  After each (re)start DECK tests
with a reference that is J current windows shorter than n and absorbs each tested
window until it holds n samples; J = 0 is the fixed reference.
Output: results/pilot/pilot_grow_heldout.csv and pilot_grow_null.csv"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, stream_specs, RES, PHIS  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

GROW = [0, 1, 2, 3, 4]
NULL_SEEDS = [900, 901, 902, 903, 904]


def heldout(args):
    J, spec = args
    X, _, drifts = load_stream("heldout", spec)
    d = DECK(arl0=20000.0, n0=1200, m0=240, grow=J, run_rule=1, burnin=1200, pooled=False)  # DECK v1 settings
    al = d.run(X, None, seed=int(spec["seed"]))
    return dict(J=J, **spec, b=d.b_, g=d.gap_, n=d.n_, m=d.m_, n1=d.n1_, Jeff=d.J_, alpha=d.alpha_,
                **evaluate(al, drifts, len(X), 1500))


def null(args):
    J, phi, seed, n0 = args
    X, _, _ = load_stream("ar", dict(stream=f"AR{phi}", kind="null", psi=phi, seed=seed))
    d = DECK(arl0=20000.0, n0=n0, m0=n0 // 5, grow=J, run_rule=1, burnin=n0, pooled=False)  # DECK v1 settings
    al = d.run(X, None, seed=seed)
    return dict(J=J, phi=phi, seed=seed, n0=n0, Jeff=d.J_, alpha=d.alpha_, **null_summary(al, len(X)))


if __name__ == "__main__":
    nw = int(os.environ.get("NW", 19))
    out = os.path.join(RES, "pilot")
    os.makedirs(out, exist_ok=True)
    with Pool(nw) as p:
        rows = p.map(heldout, [(J, s) for J in GROW for s in stream_specs("heldout")], chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "pilot_grow_heldout.csv"), index=False)
    print(df.groupby(["J", "psi"])[["f1", "precision", "recall", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
    print(df.groupby("J")[["f1", "fa_per_1000", "median_delay"]].mean().round(3).to_string())
    if "--null" in sys.argv:
        jobs = [(J, phi, s, n0) for J in (0, 2, 4) for phi in PHIS for s in NULL_SEEDS for n0 in (300, 1200)]
        with Pool(nw) as p:
            rows = p.map(null, jobs, chunksize=1)
        dn = pd.DataFrame(rows)
        dn.to_csv(os.path.join(out, "pilot_grow_null.csv"), index=False)
        print(dn.pivot_table(index=["n0", "J"], columns="phi", values="fa_per_1000", aggfunc="mean").round(3).to_string())
