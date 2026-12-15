"""Sixth design round, study 1 (development data alone): is an injected drift larger than the natural
background variation of a recorded-order stream?

For every regime-2 development stream, adjacent windows R = [c - n, c) and C = [c, c + m) slide with
step m / 2.  Three effect sizes are computed on the GPU, on the standardized stream and on its
autoregressive residuals (deck.var_v3.ar_sieve, order 1, fitted on the burn-in):
  mmd  unbiased Gaussian MMD^2 (median bandwidth of the burn-in)
  lin  squared whitened mean difference / d
  cov  squared Frobenius norm of the whitened second-moment difference / d^2
An oracle detector alarms when the effect size exceeds a threshold tau and restarts (next test n + m
later).  Reported: the F1 at the best tau of each stream (upper bound of any size-threshold rule),
the F1 at one tau shared by all streams, and the area under the curve of drift against background
block maxima.  CPU parts: stream loading and the bookkeeping of alarms.

Usage (from code/): python experiments/r6_effect.py [--n 600 --m 300]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402
from deck import gpu  # noqa: E402
from deck.metrics import evaluate  # noqa: E402
from deck.var_v3 import ar_sieve  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required (gpu-compute rule)")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--m", type=int, default=300)
ap.add_argument("--sets", default="devnatwide,devnat")
a = ap.parse_args()
N_, M_ = a.n, a.m
STEP = M_ // 2
NB = 1200
REG = json.load(open(os.path.join(B.RES, "devloop", "regimes3.json")))


def effects(Z, Bz):
    """Effect sizes of all adjacent window pairs of the (T, D) tensor Z; Bz is the burn-in part."""
    T, D = Z.shape
    mu = Bz.mean(0)
    Bc = Bz - mu
    _, S, Vt = torch.linalg.svd(Bc, full_matrices=False)
    d = min(48, Vt.shape[0])
    lam = S[:d] ** 2 / Bc.shape[0]
    W = Vt[:d].T / torch.sqrt(lam + 0.1 * lam.mean())[None, :]
    Zw = (Z - mu) @ W
    sub = Bz[torch.randperm(Bz.shape[0], generator=torch.Generator(device="cpu").manual_seed(0))[:600]]
    med = torch.median(torch.cdist(sub, sub) ** 2)
    cs = list(range(NB + N_, T - M_ + 1, STEP))
    out = np.zeros((len(cs), 3))
    for i, c in enumerate(cs):
        R, C = Z[c - N_:c], Z[c:c + M_]
        Krr = torch.exp(-torch.cdist(R, R) ** 2 / med)
        Kcc = torch.exp(-torch.cdist(C, C) ** 2 / med)
        Krc = torch.exp(-torch.cdist(R, C) ** 2 / med)
        mmd = ((Krr.sum() - N_) / (N_ * (N_ - 1)) + (Kcc.sum() - M_) / (M_ * (M_ - 1)) - 2 * Krc.mean())
        Rw, Cw = Zw[c - N_:c], Zw[c:c + M_]
        lin = ((Rw.mean(0) - Cw.mean(0)) ** 2).sum() / d
        cov = (((Rw.T @ Rw) / N_ - (Cw.T @ Cw) / M_) ** 2).sum() / d ** 2
        out[i] = [float(mmd), float(lin), float(cov)]
    return np.asarray(cs), out


def oracle(cs, s, tau, drifts, T, tol):
    """Alarms of a size-threshold detector with restart: after an alarm at boundary c the next test is
    the first boundary at least n + m later (fresh reference and current window)."""
    alarms, nxt = [], -1
    for c, v in zip(cs, s):
        if c < nxt:
            continue
        if v > tau:
            alarms.append(int(c + M_ - 1))
            nxt = c + M_ + N_
    return evaluate(alarms, drifts, T, tol)["f1"]


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


names = ["mmd", "lin", "cov"]
res = {}
for bench in a.sets.split(","):
    for spec in B.stream_specs(bench):
        if REG.get(f"{bench}|{spec['stream']}|{spec['kind']}|{spec['psi']}|{spec['seed']}") != 2:
            continue
        X, _, drifts = B.load_stream(bench, spec)
        X = np.asarray(X, dtype=np.float64)
        T = len(X)
        mu, sd = X[:NB].mean(0), X[:NB].std(0)
        sd[sd < 1e-8] = 1.0
        Zs = gpu.to_dev((X - mu) / sd)
        phi = ar_sieve(Zs[:NB].cpu().numpy(), 1)[0]
        R = Zs.clone()
        R[1:] = Zs[1:] - Zs[:-1] * phi[None, :]
        rs = R[1:NB].std(0)
        rs = torch.where(rs > 1e-8, rs, torch.ones_like(rs))
        R = (R - R[1:NB].mean(0)) / rs
        for feat, Z in (("raw", Zs), ("resid", R)):
            cs, s = effects(Z, Z[1:NB])
            d = np.asarray(drifts)
            for j, nm in enumerate(names):
                v = s[:, j]
                # drift score: largest effect with the boundary in [d - m/2, d + m]; background: block
                # maxima over four consecutive boundaries whose windows hold no drift
                pos = [v[(cs >= x - M_ // 2) & (cs <= x + M_)].max() for x in d
                       if ((cs >= x - M_ // 2) & (cs <= x + M_)).any()]
                clean = np.array([not ((d >= c - N_ - M_) & (d < c + M_ + STEP)).any() for c in cs])
                neg = [v[i:i + 4].max() for i in range(0, len(cs) - 3, 4) if clean[i:i + 4].all()]
                taus = np.quantile(v, np.linspace(0.3, 0.999, 60))
                f = [oracle(cs, v, t, drifts, T, B.TOL[bench]) for t in taus]
                res.setdefault((feat, nm), []).append(
                    dict(bench=bench, stream=spec["stream"], seed=spec["seed"], auc=auc(pos, neg),
                         best=float(max(f)), taus=taus, f=np.asarray(f), v=v, cs=cs, drifts=drifts, T=T,
                         kind=spec["kind"], tol=B.TOL[bench]))
        print(f"{bench} {spec['stream']} {spec['seed']} done", flush=True)

import pickle  # noqa: E402
pickle.dump({k: L for k, L in res.items()},
            open(os.path.join(B.RES, "devloop", f"r6_effect_{N_}_{M_}.pkl"), "wb"))

print(f"\nwindows n={N_}, m={M_}; oracle threshold per stream (upper bound) and one shared threshold")
print(f"{'features':8s}{'stat':>5s}{'AUC':>7s}{'F1 best tau per stream':>24s}{'F1 shared tau':>15s}"
      f"{'F1 shared tau / background median':>35s}")
for (feat, nm), L in res.items():
    grid = np.exp(np.linspace(np.log(1e-5), np.log(1e3), 240))
    shared = max(np.mean([oracle(x["cs"], x["v"], t, x["drifts"], x["T"], B.TOL[x["bench"]]) for x in L]) for t in grid)
    # threshold as a multiple of the stream's own median effect size (a scale-free rule)
    mult = np.exp(np.linspace(np.log(1.0), np.log(300.0), 80))
    rel = max(np.mean([oracle(x["cs"], x["v"], k * np.median(x["v"]), x["drifts"], x["T"], B.TOL[x["bench"]])
                       for x in L]) for k in mult)
    print(f"{feat:8s}{nm:>5s}{np.nanmean([x['auc'] for x in L]):7.3f}{np.mean([x['best'] for x in L]):24.3f}"
          f"{shared:15.3f}{rel:35.3f}")
print("\nper source, residual features: oracle F1 at the best threshold of each stream")
srcs = sorted({x["stream"] for x in res[("resid", "mmd")]})
print(f"{'source':14s}" + "".join(f"{f[:3] + '-' + n:>10s}" for f in ("raw", "resid") for n in names))
for s_ in srcs:
    print(f"{s_:14s}" + "".join(f"{np.mean([x['best'] for x in res[(f, n)] if x['stream'] == s_]):10.3f}"
                                for f in ("raw", "resid") for n in names))
