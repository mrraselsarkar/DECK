"""Background-level statistic of every regime-0 development stream, without running DECK.
z_b = s_b / sigma0 (s_b: unbiased Gaussian MMD^2 of adjacent windows 800/400, step 100, standardized by the
burn-in; sigma0: sd of the same quantity under random splits of the burn-in).  Saves z series.  GPU: kernels.
usage: r7d_lvl.py BENCH OUT.pkl"""
import pickle, sys, os, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from experiments.r7d_rec import effect
from deck import gpu
bench, outp = sys.argv[1], sys.argv[2]
reg = json.load(open(os.path.join(B.RES, "devloop", "regimes3.json")))
out = []
for sp in B.stream_specs(bench):
    if bench != "devreal" and reg.get(f"{bench}|{sp['stream']}|{sp['kind']}|{sp['psi']}|{sp['seed']}") != 0:
        continue
    X, y, dr = B.load_stream(bench, sp); nb = 1200
    Xs = np.asarray(X, float); mu = Xs[:nb].mean(0); sd = Xs[:nb].std(0); sd[sd < 1e-8] = 1
    Z = gpu.to_dev((Xs - mu) / sd); Zb = Z[:nb]; g = torch.Generator(device=Z.device); g.manual_seed(1)
    s0 = np.array([effect((lambda q: q[:800])(Zb[p]), Zb[p][800:1200]) for p in [torch.randperm(nb, generator=g, device=Z.device) for _ in range(40)]])
    bs, ss = [], []; b = 800
    while b + 400 <= len(X):
        bs.append(b); ss.append(effect(Z[b - 800:b], Z[b:b + 400])); b += 100
    out.append(dict(spec=sp, T=len(X), drifts=list(dr), s0=s0, b=np.array(bs), s=np.array(ss)))
    print(sp["stream"], sp["kind"], sp["psi"], flush=True)
pickle.dump(out, open(outp, "wb"))
