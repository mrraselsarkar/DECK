"""Internal change of the reference window of every period: unbiased MMD^2 between the two halves
(400/400) of the 800 samples after each restart, in units of its null sd (random splits of the burn-in).  GPU."""
import pickle, sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from experiments.r7d_rec import effect
from deck import gpu
rows = []
for f in sys.argv[2:]:
    for r in pickle.load(open(f, "rb")):
        X, y, dr = B.load_stream(r["bench"], r["spec"]); nb = r["nb"]
        Xs = np.asarray(X, float); mu = Xs[:nb].mean(0); sd = Xs[:nb].std(0); sd[sd < 1e-8] = 1
        Z = gpu.to_dev((Xs - mu) / sd); Zb = Z[:nb]; g = torch.Generator(device=Z.device); g.manual_seed(2)
        s0 = []
        for _ in range(40):
            p = torch.randperm(800, generator=g, device=Z.device); q = Zb[:800][p]; s0.append(effect(q[:400], q[400:]))
        sig = np.std(s0, ddof=1); t = nb; used = set(); tl = 2000 if r["bench"] == "devreal" else 1500
        for k, a in enumerate(r["alarms"] + [None]):
            if t + 800 <= len(X):
                h = effect(Z[t:t + 400], Z[t + 400:t + 800]) / sig
                if a is not None:
                    lab = 0
                    for d in sorted(r["drifts"]):
                        if d not in used and d <= a <= d + tl: used.add(d); lab = 1; break
                    rows.append(dict(bench=r["bench"], kind=r["spec"]["kind"], stream=r["spec"]["stream"], k=k, L=a - t, lab=lab, zH=h))
                else:
                    rows.append(dict(bench=r["bench"], kind=r["spec"]["kind"], stream=r["spec"]["stream"], k=k, L=len(X) - t, lab=-1, zH=h))
            if a is not None: t = a + 1
import pandas as pd
df = pd.DataFrame(rows); df.to_pickle(sys.argv[1]); print(df.groupby(["bench", "kind", "lab"]).zH.describe().round(2))
