"""Design variants of DECK for the development study (experiments/dev.py).

DECKX equals DECK with its defaults and adds three options:

restart : 'after' (DECK) restarts the reference after the alarm.  'loc' estimates the change
          point inside the samples since the reference start with the kernel change-point
          statistic s(L-s)/L * MMD_b^2 (Arlot, Celisse and Harchaoui, JMLR 2019) and restarts the
          reference ``loc_margin`` samples after the estimate, so the post-change samples already
          seen fill the new reference.  The new reference always ends at or after the alarm, so
          every later test sees fresh current windows.
rule    : 'runs' (DECK) needs r consecutive rejections at level alpha.  'esr' accumulates the
          window p-values as e-values with the Shiryaev-Roberts recursion
          S_k = e_k (1 + S_{k-1}) (e-detector of Shin, Ramdas and Rinaldo, 2024) and alarms when
          S_k >= (A - n)/m; e = f(p) with the calibrator of Vovk and Wang (2021).
dep_geom: 'used' (DECK) lets n0, m0 count the used samples of the gapped blocks; 'samples'
          lets them count all samples when the burn-in finds dependence.

CPU parts: index bookkeeping and the alarm list; the kernels run on the GPU as in core.py.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch

from . import gpu
from .core import DECK, BlockPermMMDTest, choose_blocks, dependence_profile


def calibrate(p: float, kind: str = "mix", kappa: float = 0.5) -> float:
    """p-to-e calibrator.  'mix': the admissible mixture calibrator of Vovk and Wang (2021),
    f(p) = (1 - p + p ln p) / (p (ln p)^2); 'kappa': f(p) = kappa p^(kappa - 1)."""
    p = min(max(p, 1e-12), 1.0)
    if kind == "kappa":
        return kappa * p ** (kappa - 1.0)
    if p >= 0.999:
        return 0.5
    lp = math.log(p)
    return (1.0 - p + p * lp) / (p * lp * lp)


class DECKX(DECK):
    name = "DECKX"

    def __init__(self, restart: str = "after", loc_margin: int = 0, loc_span: Optional[int] = None,
                 rule: str = "runs", cal: str = "mix", kappa: float = 0.5, esr_scale: float = 1.0,
                 dep_geom: str = "used", **kw):
        kw.setdefault("name", "DECKX")
        super().__init__(**kw)
        self.restart = restart
        self.loc_margin = int(loc_margin)
        self.loc_span = loc_span
        self.rule = rule
        self.cal = cal
        self.kappa = float(kappa)
        self.esr_scale = float(esr_scale)
        self.dep_geom = dep_geom

    # kernel change-point estimate on a segment (GPU)
    def _localize(self, Z: np.ndarray) -> int:
        L = Z.shape[0]
        w = max(10, min(50, L // 10))
        if L < 2 * w + 1:
            return 0
        Zt = gpu.to_dev(Z)
        D2 = gpu.sq_dists_t(Zt)
        med = gpu.median_offdiag_t(D2)
        K = sum(torch.exp(-D2 / (c * med)) for c in self.bw_mults) / len(self.bw_mults)
        S = torch.zeros((L + 1, L + 1), dtype=torch.float64, device=K.device)
        S[1:, 1:] = K.cumsum(0).cumsum(1)
        s = torch.arange(w, L - w + 1, device=K.device)
        A = S[s, s]
        SL = S[s, L]
        tot = S[L, L]
        cross = SL - A
        Bs = tot - 2.0 * SL + A
        sf = s.to(torch.float64)
        rf = L - sf
        mmd = A / sf ** 2 + Bs / rf ** 2 - 2.0 * cross / (sf * rf)
        stat = sf * rf / L * mmd
        return int(s[int(torch.argmax(stat))])

    def run(self, X: np.ndarray, y=None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0

        def encw(a, e):
            return (X[a:e] - mu) / sd

        gap = self.gap
        prof = dependence_profile(encw(0, nb), pooled=self.pooled)
        self.profile_ = prof
        if self.block in ("auto", "pw"):
            b, gap = choose_blocks(prof, rule="gap" if self.block == "auto" else "pw",
                                   c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        else:
            b = int(self.block)
        b_gap, _ = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        if self.run_rule == 0:
            self.r_ = 2 if b_gap == 1 else 1
        else:
            self.r_ = self.run_rule
        if self.dep_geom == "samples" and b > 1:
            self.geom_on_used = False
        kR, kC, n, m = self.geometry(b, gap)
        alpha = self.level(n, m, 0)
        thr = self.esr_scale * max(1.0, (self.arl0 - n) / m)
        if self.rule == "esr":
            p_max = self.p_max or 1999
        else:
            p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot,
                                h=self.h, p_max=p_max, gap=gap)
        keep = np.arange(b) < (b - gap)
        gtest = gpu.TorchBlockPerm(test)
        self.b_, self.gap_, self.n_, self.m_, self.alpha_ = b, gap, n, m, alpha
        self.b_hat_ = prof["tau"]
        self.device_ = gpu.run_info()["device"]
        self.trace_ = {"t": [], "p": [], "stat": []}
        alarms: List[int] = []
        t = nb + gap
        while t + n + m <= T:
            re = t + n
            kRj = n // b
            R = encw(t, re)[np.tile(keep, kRj)]
            Rt = gpu.to_dev(R)
            DRR = gpu.sq_dists_t(Rt)
            c = re
            alarmed = False
            streak, S = 0, 0.0
            while c + m <= T:
                C = encw(c, c + m)[np.tile(keep, kC)]
                Ct = gpu.to_dev(C)
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([DRR, RC], dim=1),
                                torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                out = gtest.pvalue(D2, kRj, kC, rng)
                p = out["p"]
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(p)
                if self.rule == "esr":
                    S = calibrate(p, self.cal, self.kappa) * (1.0 + S)
                    fire = S >= thr
                else:
                    streak = streak + 1 if p <= alpha else 0
                    fire = streak >= self.r_
                if fire:
                    a_end = c + m
                    alarms.append(a_end - 1)
                    t_new = a_end
                    if self.restart == "loc":
                        span = self.loc_span or (n + m)
                        a0 = max(t, a_end - span)
                        tau = a0 + self._localize(encw(a0, a_end))
                        t_new = tau + self.loc_margin
                        # the new reference ends at or after the alarm: later windows are fresh
                        t_new = int(min(max(t_new, a_end - n), a_end))
                    t = t_new
                    alarmed = True
                    break
                c += m
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
