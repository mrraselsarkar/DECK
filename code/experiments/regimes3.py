"""Burn-in regime of every development realization for DECK3 (0: g = 0, 1: g > 0 with a resolved
dependence range, 2: g > 0 with an unresolved range).  Burn-in 1,200 samples (MIN_BURNIN), as in the
tuned configuration.  Output: results/devloop/regimes3.json.  CPU: burn-in profiles only."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402
from deck.core import dependence_profile, choose_blocks, MIN_BURNIN  # noqa: E402
from deck.var_v3 import DECK3  # noqa: E402


def key(bench, s):
    return f"{bench}|{s['stream']}|{s['kind']}|{s['psi']}|{s['seed']}"


def main(sets=("heldout", "dev2", "devnat", "ardev")):
    out = {}
    for bench in sets:
        for s in B.stream_specs(bench):
            X, _, _ = B.load_stream(bench, s)
            Bm = np.asarray(X[:MIN_BURNIN], dtype=np.float64)
            sd = Bm.std(0); sd[sd < 1e-8] = 1.0
            Z = (Bm - Bm.mean(0)) / sd
            prof = dependence_profile(Z, pooled=True)
            b, g = choose_blocks(prof, rule="gap", c_gap=1.5, r_used=1.0, b_max=400)
            out[key(bench, s)] = 0 if b == 1 else (2 if DECK3.unresolved(prof, len(Z)) else 1)
    json.dump(out, open(os.path.join(B.RES, "devloop", "regimes3.json"), "w"), indent=0)
    for bench in sets:
        v = [r for k, r in out.items() if k.startswith(bench + "|")]
        print(bench, {r: v.count(r) for r in (0, 1, 2)})


if __name__ == "__main__":
    main()
