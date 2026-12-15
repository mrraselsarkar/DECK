"""Merge traces with the verdict of the present screen (windows 800/400, vk 1.5, q 0.85, k0 8, back 1) and
report feature separation.  CPU bookkeeping + GPU effect sizes (CUDA via deck.var_r7e).
usage: python experiments/r7e_ana.py OUT.pkl trace1.pkl [trace2.pkl ...]"""
import os, sys, pickle, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
from experiments import bench as B
from deck.var_r7e import DECKR7e
import json
cfg = json.load(open(os.path.join(CODE, "..", "results", "devloop", "r7_base_cfg.json")))[0]
out = sys.argv[1]
def screen_path(det, Z, nb, vn=800, vm=400, step=100):
    bs, es, rat = [], [], []
    hist = []
    b = vn
    T = Z.shape[0]
    while b + vm <= T:
        s = det._effect(Z[b - vn:b], Z[b:b + vm])
        q = max(0.0, float(np.quantile(hist, 0.85))) if len(hist) >= 8 else np.inf
        bs.append(b); es.append(s); rat.append(s / q if q > 0 else (np.inf if len(hist) >= 8 else 0.0))
        hist.append(s); b += step
    return np.array(bs), np.array(es), np.array(rat)
rows = []
for f in sys.argv[2:]:
    for r in pickle.load(open(f, "rb")):
        spec = r["spec"]
        if not r["cands"]:
            continue
        X, y, drifts = B.load_stream(os.environ.get("BENCH") or ("devreal" if spec["stream"] in ("inc_bal", "inc_imb") else "devwide"), spec)
        d = DECKR7e(**cfg)
        X = np.asarray(X, dtype=np.float64)
        nb = min(d.burnin, len(X))
        B0 = X[:nb]; mu = B0.mean(0); sd = B0.std(0); sd[sd < 1e-8] = 1.0
        from deck import gpu
        Z = gpu.to_dev((X - mu) / sd)
        bs, es, rat = screen_path(d, Z, nb)
        for cd in r["cands"]:
            c, t, m = cd["c"], cd["t"], cd["m"]
            lo = max(c - 400, t + 800 - 1)
            sel = (bs > lo) & (bs <= c + m - 400)
            cd2 = {k: v for k, v in cd.items() if k not in ("ps", "ts")}
            cd2["scr_ratio"] = float(rat[sel].max()) if sel.any() else 0.0
            cd2["scr_keep"] = cd2["scr_ratio"] > 1.5
            cd2["scr_ratio_eff"] = float(es[sel].max()) if sel.any() else 0.0
            cd2["ps"] = cd["ps"]; cd2["ts"] = cd["ts"]
            cd2.update({"stream": spec["stream"], "kind": spec["kind"], "psi": spec.get("psi"), "seed": spec["seed"], "ndrift": len(r["drifts"])})
            rows.append(cd2)
        print(spec["stream"], spec["kind"], len(r["cands"]), flush=True)
df = pd.DataFrame(rows)
df.to_pickle(out)
print(df.groupby(["kind", "label", "scr_keep"]).size())
