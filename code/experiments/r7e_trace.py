"""Trace the candidates (streaks of the unchanged regime-0 test) of DECK on development streams.
usage: python experiments/r7e_trace.py BENCH OUT.pkl [part nparts]   GPU (CUDA) via deck.var_r7e; CPU: labels."""
import json, os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
from experiments import bench as B, devloop as L
from deck.var_r7e import DECKR7e
bench, out = sys.argv[1], sys.argv[2]
part, nparts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
cfg = json.load(open(os.path.join(CODE, "..", "results", "devloop", "r7_base_cfg.json")))[0]
rows = []
specs = B.stream_specs(bench)
tol = B.TOL[bench] if hasattr(B, "TOL") else None
import inspect
for i, spec in enumerate(specs):
    if i % nparts != part: continue
    X, y, drifts = B.load_stream(bench, spec)
    d = DECKR7e(trace=True, pol="none", **cfg)
    if d._decide(np.asarray(X, dtype=np.float64), min(d.burnin, len(X)))[0] != 0:
        continue
    al = d.run(X, None, seed=int(spec["seed"]))
    tl = {"devwide": 1500, "devreal": 2000, "devnat": 2000, "heldout": 1500, "dev2": 1500}[bench]
    T = len(X)
    dr = np.asarray(sorted(drifts)); ends = np.minimum(dr + tl, np.append(dr[1:], T)) if len(dr) else dr
    seen = set()
    cl = getattr(d, "cands_", [])
    for cd in cl:
        a = cd["c"] + cd["m"] - 1
        lab = "FP"; j = -1
        for k, (nu, e) in enumerate(zip(dr, ends)):
            if nu <= a < e:
                j = k; lab = "TP" if k not in seen else "RED"
                seen.add(k)
        cd["label"] = lab; cd["drift_j"] = j
        cd["nearest_drift_dist"] = float(a - dr[dr <= a].max()) if (dr <= a).any() else float("nan")
    rows.append(dict(spec=spec, T=T, drifts=list(map(int, dr)), alarms=list(map(int, al)), cands=cl, branch=getattr(d, "branch_", None)))
    print(i, spec["stream"], spec["kind"], spec.get("psi"), "branch", rows[-1]["branch"], "alarms", len(al), "cands", len(cl), flush=True)
    pickle.dump(rows, open(out, "wb"))
