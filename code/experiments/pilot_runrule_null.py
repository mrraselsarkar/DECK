"""Validity pilot of the dependence-switched run rule (run_rule=0) on null AR(1)
streams with seeds that no reported study uses (900-909).
Output: results/pilot/pilot_runrule_null.csv"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import load_stream, RES  # noqa: E402
from deck.core import DECK  # noqa: E402
from deck.metrics import null_summary  # noqa: E402

PHI = [float(v) for v in os.environ["PHIS"].split(",")] if "PHIS" in os.environ else [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]
TAG = os.environ.get("TAG", "")
SEEDS = list(range(900, 910))
BURN = int(os.environ.get("BURN", 0)) or None
V1 = bool(os.environ.get("V1"))   # DECK v1: one rejection, burn-in n0, no pooled cut-off


def one(args):
    rule, phi, seed, n0 = args
    X, _, _ = load_stream("ar", dict(stream=f"AR{phi}", kind="null", psi=phi, seed=seed))
    if V1:
        d = DECK(arl0=20000.0, n0=n0, m0=n0 // 5, run_rule=1, burnin=n0, pooled=False)
    else:
        d = DECK(arl0=20000.0, n0=n0, m0=n0 // 5, run_rule=rule, burnin=BURN or n0)
    al = d.run(X, None, seed=seed)
    return dict(rule=rule, phi=phi, seed=seed, n0=n0, burnin=d.burnin, r=d.r_, g=d.gap_, alpha=d.alpha_,
                device=getattr(d, "device_", "cpu"), **null_summary(al, len(X)))


if __name__ == "__main__":
    rules = (1,) if V1 else ((0,) if BURN else (1, 0))
    jobs = [(rule, phi, s, n0) for rule in rules for phi in PHI for s in SEEDS for n0 in (300, 1200)]
    with Pool(int(os.environ.get("NW", 19))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "pilot", f"pilot_runrule_null{'_burn' + str(BURN) if BURN else ''}{TAG}.csv"), index=False)
    print(df.pivot_table(index=["n0", "rule"], columns="phi", values="n_alarms", aggfunc="sum").to_string())
    print(df.pivot_table(index=["n0"], columns="phi", values="r", aggfunc=lambda s: (s == 2).sum()).to_string())
    print("allowed alarms per cell:", 10 * 20000 / 20000.0)
