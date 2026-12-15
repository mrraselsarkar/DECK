"""DECK with a lagged moving reference (nonstationary streams).

For the current window C = [c, c+m) the reference is the n samples ending L
samples before c, R = [c-L-n, c-L), and never reaches back before the last
restart.  After an alarm the detector restarts right after the alarm; the first
test is at c = t + n + L, then c advances by m.

ARL bound (no independence between tests needed).  Under H0 every test is a
level-alpha block-permutation test whatever (R, C) is, so by the union bound
P(first rejection among the first k tests) <= k alpha, i.e. P(tau > k) >=
(1 - k alpha)_+ and E[tau] >= S(alpha) = sum_{k=0}^{floor(1/alpha)} (1 - k alpha).
With one rejection per alarm the run length satisfies ARL >= n + L + m S(alpha);
alpha is the largest level with this bound >= arl0 (``scan_level(arl0, n+L, m)``),
capped at 0.5.  The statistic stays a fixed function of the pooled used blocks.

Gate (``gate``): decided once on the burn-in only.  'stat': block-permutation
MMD test of the first against the second half of the burn-in (level gate_alpha);
'unres': the correlogram of a leading PC / the pooled trace has no cut-off in the
lag range; 'either'; 'both' (unres and stat); 'always'; 'none' (always the fixed reference of DECK).
When the gate declares the burn-in stationary the plain fixed-reference DECK
runs.  The ARL bound holds in both branches (the gate depends on the burn-in alone).
"""
from __future__ import annotations

import copy
import math
from typing import List

import numpy as np
import torch

from .core import (DECK, BlockPermMMDTest, dependence_profile, choose_blocks, scan_level)
from .base import sq_dists
from . import gpu


class MovRefDECK(DECK):
    name = "DECK-movref"

    def __init__(self, lag: int = 0, gate: str = "always", gate_alpha: float = 0.01,
                 lag_mode: str = "abs", **kw):
        super().__init__(**kw)
        self.lag = int(lag)
        self.gate = gate
        self.gate_alpha = float(gate_alpha)
        self.lag_mode = lag_mode   # 'abs': L = lag samples; 'm': L = lag*m; 'n': L = lag*n

    # -- stationarity gate on the burn-in ------------------------------------
    def _gate(self, Zb, b, gap, prof, rng):
        if self.gate == "always":
            return True
        if self.gate == "none":
            return False
        N = Zb.shape[0]
        m_max = int(math.ceil(math.sqrt(N))) + max(5, int(math.ceil(math.log10(N))))
        unres = max(prof.get("m_hat", 0), prof.get("m_pool", 0)) >= m_max
        self.unres_ = bool(unres)
        stat = False
        self.gate_p_ = None
        if self.gate in ("stat", "either", "both"):
            k = N // b
            kR = k // 2
            kC = k - kR
            keep = np.tile(np.arange(b) < (b - gap), k)
            Z = Zb[:k * b][keep]
            test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot,
                                    h=self.h, p_max=999, gap=gap)
            g = gpu.TorchBlockPerm(test)
            D2 = gpu.sq_dists_t(gpu.to_dev(Z))
            out = g.pvalue(D2, kR, kC, rng)
            self.gate_p_ = out["p"]
            stat = out["p"] <= self.gate_alpha
        if self.gate == "unres":
            return unres
        if self.gate == "stat":
            return stat
        if self.gate == "both":      # unresolved dependence range AND weak evidence of a mean shift
            return unres and self.gate_p_ <= self.gate_alpha
        return stat or unres

    def run(self, X, y=None, seed: int = 0):
        if self.encoder is not None or self.prewhiten or self.block not in ("auto", "pw"):
            raise ValueError("MovRefDECK supports the standardised auto-block configuration only")
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Z = (X - mu) / sd
        prof = dependence_profile(Z[:nb], pooled=self.pooled)
        self.profile_ = prof
        b_gap, _ = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        self.branch_ = 0 if b_gap == 1 else 1
        b, gap = choose_blocks(prof, rule="gap" if self.block == "auto" else "pw",
                               c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        self.moving_ = self._gate(Z[:nb], b, gap, prof, np.random.default_rng(seed + 777))
        if not self.moving_:
            return super().run(X, y, seed)
        C = self
        if self.dep and self.branch_ == 1:
            C = copy.copy(self)
            for k, v in self.dep.items():
                setattr(C, k, v)
        kR, kC, n, m = C.geometry(b, gap)
        L = int(self.lag * (m if self.lag_mode == "m" else n if self.lag_mode == "n" else 1))
        self.r_ = 1
        alpha = float(C.alpha) if C.alpha is not None else scan_level(C.arl0, n + L, m)
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot,
                                h=self.h, p_max=p_max, gap=gap)
        gtest = gpu.TorchBlockPerm(test)
        keepR = np.tile(np.arange(b) < (b - gap), kR)
        keepC = np.tile(np.arange(b) < (b - gap), kC)
        self.gap_, self.b_, self.n_, self.m_, self.alpha_, self.L_ = gap, b, n, m, alpha, L
        self.device_ = gpu.run_info()["device"]
        self.trace_ = {"t": [], "p": [], "stat": []}
        alarms: List[int] = []
        t = nb + gap
        while t + n + L + m <= T:
            c = t + n + L
            alarmed = False
            while c + m <= T:
                Rt = gpu.to_dev(Z[c - L - n:c - L][keepR])
                Ct = gpu.to_dev(Z[c:c + m][keepC])
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([gpu.sq_dists_t(Rt), RC], dim=1),
                                              torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                out = gtest.pvalue(D2, kR, kC, rng)
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(out["p"])
                self.trace_["stat"].append(out["t"])
                if out["p"] <= alpha:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += m
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
