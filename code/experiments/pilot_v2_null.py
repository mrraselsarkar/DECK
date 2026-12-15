"""Validity pilot of the DECK design steps on null AR(1) streams (GPU).

Seeds 900-909, which no reported study uses.  All variants use the tuned configurations of DECK
(Theta_0 and Theta_1 of results/tuned.json) at the common target A = 20,000 of the AR(1) studies:
  switch         dependence switch (two rejections when g = 0), burn-in floor 1,200,
                 pooled cut-off                                                     (DECK)
  switch_nopool  as switch without the pooled-correlogram fallback
  switch_nofloor as switch_nopool with the burn-in max(n0 of Theta_0, n0 of Theta_1) (no floor)
  single         one rejection per alarm, floor, pooled                             (DECK-single)
  single_nopool  as single without the pooled fallback
  deck           the final three-regime DECK (deck/var_v3.py) at A = 20,000
The first five variants study the two-regime detector (DECK-v2 in results/tuned.json), whose burn-in,
pooled cut-off and switch the final DECK keeps.
Output: results/pilot/pilot_v2_null.csv.  Kernel work runs on the GPU (deck.gpu);
stream generation and the bookkeeping of alarms stay on the CPU.
"""
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import json  # noqa: E402

from experiments.bench import load_stream, RES, common_target_params  # noqa: E402
from deck.core import DECK, MIN_BURNIN  # noqa: E402
from deck.metrics import null_summary  # noqa: E402
from deck import gpu  # noqa: E402

PHI = [0.0, 0.03, 0.05, 0.08, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]
SEEDS = list(range(900, 910))
_TUNED = json.load(open(os.path.join(RES, "tuned.json")))
BASE = common_target_params("DECK-v2", _TUNED, 20000.0)
BASE3 = common_target_params("DECK", _TUNED, 20000.0)
BASE.pop("run_rule", None)
NOFLOOR = max(int(BASE["n0"]), int(BASE.get("dep", {}).get("n0", 0)))
VARS = {
    "switch": dict(run_rule=0, burnin=max(NOFLOOR, MIN_BURNIN), pooled=True),
    "switch_nopool": dict(run_rule=0, burnin=max(NOFLOOR, MIN_BURNIN), pooled=False),
    "switch_nofloor": dict(run_rule=0, burnin=NOFLOOR, pooled=False),
    "single": dict(run_rule=1, burnin=max(NOFLOOR, MIN_BURNIN), pooled=True),
    "single_nopool": dict(run_rule=1, burnin=max(NOFLOOR, MIN_BURNIN), pooled=False),
    "deck": None,
}


def one(args):
    v, phi, seed = args
    X, _, _ = load_stream("ar", dict(stream=f"AR{phi}", kind="null", psi=phi, seed=seed))
    if v == "deck":
        from deck.var_v3 import DECK3
        d = DECK3(**BASE3)
    else:
        d = DECK(**BASE, **VARS[v])
    t0 = time.perf_counter()
    al = d.run(X, None, seed=seed)
    return dict(var=v, phi=phi, seed=seed, burnin=d.burnin, r=d.r_, g=d.gap_, alpha=d.alpha_,
                device=getattr(d, "device_", "cpu"), runtime=time.perf_counter() - t0,
                **null_summary(al, len(X)))


if __name__ == "__main__":
    gpu.device()                       # stop here when CUDA is missing
    vs = sys.argv[1:] or list(VARS)
    jobs = [(v, phi, s) for v in vs for phi in PHI for s in SEEDS]
    with Pool(int(os.environ.get("NW", 10))) as p:
        rows = p.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df = df.assign(**gpu.run_info()) if "torch" not in df else df
    path = os.path.join(RES, "pilot", "pilot_v2_null.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old["var"].isin(df["var"].unique())], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(df.pivot_table(index=["var"], columns="phi", values="n_alarms", aggfunc="sum").to_string())
    print("allowed alarms per cell (10 seeds x 20,000 samples / A):", 10 * 20000 / 20000.0)
