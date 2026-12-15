"""Recorder for the activation-rule study (development data only).  Runs the frozen DECK3 on a stream and
saves alarms, the test trace (t, p, stat) and the adjacent-window effect series (windows nw/mw, step 100)
of the standardized stream.  GPU for all kernel work (CUDA required); CPU: bookkeeping.
usage: r7d_rec.py BENCH OUT.pkl [workers]"""
import json, os, pickle, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
from experiments import bench as B
from deck import gpu
import torch
assert torch.cuda.is_available()
CFG = json.load(open(os.path.join(B.RES, "devloop", "r7_base_cfg.json")))[0]
BW = (0.25, 0.5, 1.0, 2.0, 4.0)

def effect(P, Q):
    n, m = P.shape[0], Q.shape[0]
    D = gpu.sq_dists_t(torch.cat([P, Q])); med = gpu.median_offdiag_t(D); best = -1e9
    for c in BW:
        K = torch.exp(-D / (c * med)); K.fill_diagonal_(0.0)
        v = (K[:n, :n].sum() / (n * (n - 1.0)) + K[n:, n:].sum() / (m * (m - 1.0)) - 2.0 * K[:n, n:].sum() / (n * m))
        best = max(best, float(v))
    return best

def job(a):
    bench, spec = a
    from deck.var_v3 import DECK3
    X, y, drifts = B.load_stream(bench, spec)
    d = DECK3(**CFG); al = d.run(X, None, seed=int(spec["seed"]))
    Xs = np.asarray(X, float); nb = d.burnin; mu = Xs[:nb].mean(0); sd = Xs[:nb].std(0); sd[sd < 1e-8] = 1
    Z = gpu.to_dev((Xs - mu) / sd)
    out = dict(spec=spec, bench=bench, drifts=list(drifts), T=len(X), alarms=[int(v) for v in al], branch=d.branch_,
               trace={k: np.asarray(v) for k, v in d.trace_.items()}, n=d.n_, m=d.m_, nb=nb, eff={})
    for nw, mw in ((400, 400), (800, 400)):
        bs, ss = [], []
        b = nw
        while b + mw <= len(X):
            bs.append(b); ss.append(effect(Z[b - nw:b], Z[b:b + mw])); b += 100
        out["eff"][(nw, mw)] = (np.asarray(bs), np.asarray(ss))
    return out

if __name__ == "__main__":
    bench, outp = sys.argv[1], sys.argv[2]; w = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    specs = B.stream_specs(bench)
    reg = json.load(open(os.path.join(B.RES, "devloop", "regimes3.json")))
    if bench == "devwide":
        specs = [s for s in specs if reg.get(f"{bench}|{s['stream']}|{s['kind']}|{s['psi']}|{s['seed']}") == 0]
    print(bench, len(specs), flush=True)
    res = []
    with Pool(w) as p:
        for i, r in enumerate(p.imap_unordered(job, [(bench, s) for s in specs]), 1):
            res.append(r); print(i, r["spec"]["stream"], r["spec"]["kind"], len(r["alarms"]), flush=True)
    pickle.dump(res, open(outp, "wb"))
