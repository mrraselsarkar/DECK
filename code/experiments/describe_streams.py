import sys, json, numpy as np
sys.path.insert(0, '.')
from deck import streams as S
from deck.core import dependence_profile
out = {}
def prof(X, n=1000, starts=(0,)):
    taus, rho1 = [], []
    for st in starts:
        B = X[st:st+n].astype(np.float64)
        B = (B - B.mean(0)) / np.where(B.std(0) > 1e-8, B.std(0), 1)
        p = dependence_profile(B); taus.append(p["tau"])
        # lag-1 autocorrelation of the first PC score
        U, Sv, Vt = np.linalg.svd(B - B.mean(0), full_matrices=False)
        sc = U[:, 0] * Sv[0]; rho1.append(np.corrcoef(sc[:-1], sc[1:])[0, 1])
    return float(np.median(taus)), float(np.median(rho1))
for name in S.USP_FILES:
    X, y = S.load_usp(name)
    T = len(X); starts = np.linspace(0, T - 1000, 5).astype(int)
    tau, r1 = prof(X, starts=starts)
    out[name] = dict(T=int(T), D=int(X.shape[1]), K=int(y.max()+1), tau=tau, rho1_pc1=r1)
    print(f"{name:16s} T={T:7d} D={X.shape[1]:5d} K={y.max()+1:2d}  tau_hat={tau:7.2f}  rho1(PC1)={r1:5.2f}", flush=True)
json.dump(out, open("../results/stream_summary.json", "w"), indent=1)
