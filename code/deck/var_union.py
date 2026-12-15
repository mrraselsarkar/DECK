"""DECK with a union of statistics (whitened mean, covariance, whitened Gaussian, soft-max).

Every added statistic is an unbiased U-statistic with a kernel K(z,z') that is a fixed function of the
two samples (the whitening map W is fixed on the burn-in, before monitoring), so it is computed from the
same block-summed zero-diagonal matrices as the Gaussian kernels and shares the block permutation.
  lin : K = <Wz, Wz'>/d            unbiased MMD^2 = ||mean_R - mean_C||^2 (Hotelling-type, ridge-whitened)
  cov : K = <Wz, Wz'>^2/d^2        unbiased MMD^2 = ||E_R[zz^T]-E_C[zz^T]||_F^2 (whitened 2nd moments)
  wg  : K = exp(-|Wz-Wz'|^2/(c med)) Gaussian kernels on whitened (Mahalanobis) features
agg='fuse': soft-max (log-sum-exp) of the pilot-standardised statistics instead of the hard max.
"""
from __future__ import annotations
import math
import copy
from typing import List
import numpy as np
import torch

from . import gpu
from .core import (DECK, BlockPermMMDTest, dependence_profile, choose_blocks)


class FusePerm(gpu.TorchBlockPerm):
    def __init__(self, test, agg="max", beta=1.0):
        super().__init__(test)
        self.agg, self.beta = agg, float(beta)

    def _comb(self, z):  # z (L,P)
        if self.agg == "fuse":
            b = self.beta
            return (torch.logsumexp(b * z, dim=0) - math.log(z.shape[0])) / b
        return z.max(dim=0).values

    def pvalue(self, D2, kR, kC, rng, extra=None):
        t = self.t
        k = kR + kC
        bk = t.b - t.gap
        n_eff, m_eff = float(kR * bk), float(kC * bk)
        Ms, r, tot = self.kernel_blocks(D2, k, extra)

        def draw(P):
            return np.argsort(rng.random((P, k)), axis=1)[:, :kC]
        s_obs = self._stats(Ms, r, tot, np.arange(kR, k)[None, :], k, n_eff, m_eff)[:, 0]
        s_pil = self._stats(Ms, r, tot, draw(t.n_pilot), k, n_eff, m_eff)
        mu = s_pil.mean(dim=1)
        sd = s_pil.std(dim=1, unbiased=True)
        sd = torch.where(sd > 1e-12, sd, torch.full_like(sd, 1e-12))
        t_obs = float(self._comb(((s_obs - mu) / sd)[:, None])[0])
        thr = t_obs - 1e-9 * max(1.0, abs(t_obs))
        drawn, exceed = 0, 0
        while drawn < t.p_max:
            P = min(t.batch, t.p_max - drawn)
            s = self._stats(Ms, r, tot, draw(P), k, n_eff, m_eff)
            tt = self._comb((s - mu[:, None]) / sd[:, None])
            ex = (tt >= thr).cpu().numpy()
            cum = exceed + np.cumsum(ex)
            hit = np.nonzero(cum >= t.h)[0]
            if hit.size:
                L = drawn + int(hit[0]) + 1
                return {"p": t.h / L, "t": t_obs, "draws": L}
            exceed = int(cum[-1])
            drawn += P
        return {"p": (exceed + 1.0) / (t.p_max + 1.0), "t": t_obs, "draws": drawn}


class VarUnion(DECK):
    name = "DECK-U"

    def __init__(self, stats="lin,cov", wd=48, ridge=0.1, wg_mults=(0.5, 1.0, 2.0), agg="max",
                 beta=1.0, **kw):
        super().__init__(**kw)
        self.stats = tuple(s for s in str(stats).split(",") if s)
        self.wd, self.ridge = int(wd), float(ridge)
        self.wg_mults = tuple(wg_mults)
        self.agg, self.beta = agg, float(beta)

    def _whitener(self, Bs):
        """Ridge-regularised PCA whitening fixed on the (standardised) burn-in."""
        Bc = gpu.to_dev(Bs - Bs.mean(0))
        U, S, Vt = torch.linalg.svd(Bc, full_matrices=False)
        d = min(self.wd, Vt.shape[0])
        lam = S[:d] ** 2 / Bc.shape[0]
        lam_r = lam + self.ridge * lam.mean()
        return Vt[:d].T / torch.sqrt(lam_r)[None, :], torch.as_tensor(Bs.mean(0), dtype=torch.float64, device=gpu.device())

    def _extras(self, Rw, Cw, D2):
        P = torch.cat([Rw, Cw], dim=0)
        d = P.shape[1]
        G = P @ P.T
        ex = []
        for s in self.stats:
            if s == "lin":
                ex.append(G / d)
            elif s == "cov":
                ex.append((G / d) ** 2)
            elif s == "wg":
                Dw = gpu.sq_dists_t(P)
                med = gpu.median_offdiag_t(Dw)
                ex += [torch.exp(-Dw / (c * med)) for c in self.wg_mults]
        return ex

    def run(self, X, y=None, seed: int = 0):
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Bs = (B - mu) / sd
        Wm, cm = self._whitener(Bs)

        def enc0(A):
            return (A - mu) / sd

        prof = dependence_profile(enc0(B), pooled=self.pooled)
        self.profile_ = prof
        b_gap, _ = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        self.branch_ = 0 if b_gap == 1 else 1
        C = self
        if self.dep and self.branch_ == 1:
            C = copy.copy(self)
            for k, v in self.dep.items():
                setattr(C, k, v)
        b, gap = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        kR, kC, n, m = C.geometry(b, gap)
        self.r_ = (2 if b_gap == 1 else 1) if C.run_rule == 0 else int(C.run_rule)
        C.r_ = self.r_
        J = 0
        n1 = n
        alpha = C.level(n, m, J)
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot, h=self.h, p_max=p_max, gap=gap)
        keep = np.arange(b) < (b - gap)
        gtest = FusePerm(test, self.agg, self.beta)
        self.b_, self.n_, self.m_, self.alpha_, self.gap_ = b, n, m, alpha, gap
        alarms: List[int] = []
        t = nb + gap
        while t + n1 + m <= T:
            re = t + n1
            kRj = (re - t) // b
            R = enc0(X[t:re])[np.tile(keep, kRj)]
            Rt = gpu.to_dev(R)
            Rw = (Rt - cm) @ Wm
            DRR = gpu.sq_dists_t(Rt)
            c = re
            alarmed = False
            streak = 0
            while c + m <= T:
                Ct = gpu.to_dev(enc0(X[c:c + m])[np.tile(keep, kC)])
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([DRR, RC], dim=1), torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                extra = self._extras(Rw, (Ct - cm) @ Wm, D2) if self.stats else None
                out = gtest.pvalue(D2, kRj, kC, rng, extra=extra)
                streak = streak + 1 if out["p"] <= alpha else 0
                if streak >= self.r_:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += m
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
