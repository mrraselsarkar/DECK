"""DECK-R7b: relevance screen on adjacent windows for the alarms of a busy stream (regime 0 by default).

Motivation (development streams with real drift; experiments/r7b_diag.py, r7b_eff.py).  Between the
documented changes the recordings keep changing at a small scale, so the fixed-reference test of DECK
rejects again and again (a reference older than a few thousand samples is stale) and every such alarm
counts against precision.  The documented changes (jumps and reversals) are the ones that are LARGE
between two adjacent windows: at the documented points of the abrupt and incabr streams the adjacent
window effect size is among the top 1 to 3 per cent of the stream's own history, a factor 3 to 20
above its 0.85-quantile, while the many undocumented changes are mostly a factor 1 to 2.

Change on top of DECK3 (regime 0 = burn-in finds no serial dependence; the other regimes call
DECK3.run unchanged, so their alarms are identical):
  * the fixed-reference test of DECK3 is run exactly as before (reference R of n samples after the
    last restart, disjoint current windows C of m samples, r = 2 consecutive rejections, same level
    alpha, same aggregate statistic);
  * a screen runs beside it: boundaries b advance by vstep*m; at each boundary the effect size
    s_b is the largest observed unbiased Gaussian MMD^2 (the bandwidths of DECK) between the windows
    [b-m, b) and [b, b+m), no permutation; b is flagged when s_b > vk * Q_vq(s_b' : b' < b) once vk0
    earlier boundaries exist (burn-in boundaries included);
  * after r consecutive rejections an alarm is raised when a flagged boundary lies in
    (c - back*m, c + m - m] for the current window start c; otherwise the rejections are discarded and,
    with restart = "stale", the reference is kept (restart = "refresh": a silent restart after the
    current window);
  * the screen is demanded of a stream that keeps rejecting alone ("busy" stream): it is applied when
    the number of rejections among all tests so far exceeds what the level allows, i.e. the binomial
    tail P(Bin(N, alpha) >= K) is below ``gate`` (default 1e-3).  A stream with rare drifts is never
    busy and alarms exactly as DECK3 does.

Guarantee: an alarm requires r consecutive rejections of the fixed-reference test, whose level
solves the run-length bound of DECK3 (core.DECK.level).  The screen and the silent restart only
suppress alarms.  Let N be the first step at which the tests of the first reference period have r
consecutive rejections; no alarm comes before N, hence E[first alarm] >= E[N] >= arl0 under the null
(the bound of core.DECK.level, which needs only a fresh reference and exact tests).  After a silent
restart the same holds from the new reference, and every earlier period ended at a step where an
alarm would have been due, so the first alarm is later than N.  After an alarm the procedure restarts
as in DECK3.  The screen is a fixed function of the data, so no level argument enters it.

Literature: relevance of a change relative to a threshold, Dette and Wied, "Detecting relevant changes
in time series models" (JRSS B 2016); windows at adjacent positions, Kifer, Ben-David and Gehrke,
"Detecting change in data streams" (VLDB 2004); the kernel effect size, Gretton et al., "A kernel
two-sample test" (JMLR 2012); abrupt change versus gradual drift, Gama et al., "A survey on concept
drift adaptation" (ACM Computing Surveys 2014).

CPU parts: window bookkeeping, the permutation index arrays and the quantiles; kernel work on the GPU
(CUDA required).
"""
from __future__ import annotations

import copy
import math

import numpy as np
from scipy.stats import binom

from . import gpu
from .core import BlockPermMMDTest, choose_blocks, dependence_profile
from .var_v3 import DECK3, _AggPerm


class DECKR7b(DECK3):
    name = "DECK-R7b"

    def __init__(self, adj: bool = True, vk: float = 3.0, vq: float = 0.85, vk0: int = 8,
                 vstep: float = 0.25, back: float = 2.0, restart: str = "stale", regimes: str = "0", gate=1e-3, **kw):
        super().__init__(**kw)
        self.adj = bool(adj)
        self.vk, self.vq, self.vk0 = float(vk), float(vq), int(vk0)
        self.vstep, self.back = float(vstep), float(back)
        self.restart = str(restart)
        self.gate = None if gate is None else float(gate)   # None: screen always on
        self.regimes = str(regimes)         # regimes of DECK3 whose alarms pass the screen: "0", "01"

    def _decide(self, X, nb):
        """Regime of DECK3 for the burn-in (same rule as DECK3.run); returns (regime, prof, br, b, gap, cfg)."""
        B = np.asarray(X[:nb], dtype=np.float64)
        mu, sd = B.mean(0), B.std(0)
        sd[sd < 1e-8] = 1.0
        Bs = (B - mu) / sd
        prof = dependence_profile(Bs, pooled=self.pooled)
        br, gr = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        un = self.unresolved(prof, nb)
        if br == 1:
            reg, cfg = 0, None
        elif un and self.ld:
            reg, cfg = 2, self.ld
        else:
            reg, cfg = 1, self.dep3
        return reg, prof, br, br, gr, cfg, Bs, mu, sd

    def _effect(self, P, Cw):
        """Largest observed unbiased Gaussian MMD^2 over the bandwidths (median heuristic, pooled)."""
        n, m = P.shape[0], Cw.shape[0]
        D = gpu.sq_dists_t(gpu.torch.cat([P, Cw]))
        med = gpu.median_offdiag_t(D)
        best = -1e9
        for c in self.bw_mults:
            K = gpu.torch.exp(-D / (c * med))
            K.fill_diagonal_(0.0)
            v = (K[:n, :n].sum() / (n * (n - 1.0)) + K[n:, n:].sum() / (m * (m - 1.0))
                 - 2.0 * K[:n, n:].sum() / (n * m))
            best = max(best, float(v))
        return best

    def run(self, X, y=None, seed: int = 0):
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        if (not self.adj or self.block != "auto" or self.encoder is not None or self.prewhiten):
            self.adj_state_ = "inactive"
            return super().run(X, y, seed)
        regime, prof, b_reg, b, gap, cfg, Bs, mu, sd = self._decide(X, nb)
        if str(regime) not in self.regimes:
            self.adj_state_ = "inactive"
            return super().run(X, y, seed)
        self.adj_state_ = "active"
        rng = np.random.default_rng(seed)
        self.profile_ = prof
        self.branch_ = regime
        self.branch2_ = regime
        self.pfilt_ = 0
        C = copy.copy(self)
        if cfg:
            for k_, v_ in cfg.items():
                setattr(C, k_, v_)
        stats = tuple(s for s in str(C.stats or "").split(",") if s)
        kR, kC, n, m = C.geometry(b, gap)
        r = (2 if b_reg == 1 else 1) if C.run_rule == 0 else int(C.run_rule)
        C.r_ = r
        if gap > 0 and self.r_used > 1:
            _, g1 = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=1.0, b_max=self.b_max)
            for ru in range(int(self.r_used), 0, -1):
                b, gap = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=float(ru), b_max=self.b_max)
                kR, kC, n, m = C.geometry(b, gap)
                if ru == 1 or (gap >= g1 and math.comb(kR + kC, kC) >= math.ceil(20.0 / C.level(n, m, 0))):
                    break
            self.r_used_ = ru
        alpha = C.level(n, m, 0)
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot, h=self.h,
                                p_max=p_max, gap=gap)
        gtest = _AggPerm(test)
        Wm = cm = None
        if stats:
            Wm, cm = self._whitener(Bs)
        keepR = gpu.torch.as_tensor(np.tile(np.arange(b) < (b - gap), kR), device=gpu.device())
        keepC = gpu.torch.as_tensor(np.tile(np.arange(b) < (b - gap), kC), device=gpu.device())
        self.b_, self.gap_, self.n_, self.m_, self.alpha_, self.L_ = b, gap, n, m, alpha, 0
        self.r_ = r
        self.device_ = gpu.run_info()["device"]
        self.trace_ = {"t": [], "p": []}
        Z_all = gpu.to_dev((X - mu) / sd)

        # screen on adjacent windows of m samples; boundaries every vstep*m samples from the burn-in on
        w = m
        step = max(1, int(round(self.vstep * m)))
        scr = {"b": w, "hist": [], "flag": []}

        def screen_upto(t_avail):
            while scr["b"] + w <= t_avail:
                b_ = scr["b"]
                s_ = self._effect(Z_all[b_ - w:b_], Z_all[b_:b_ + w])
                if len(scr["hist"]) >= self.vk0 and s_ > self.vk * max(0.0, float(np.quantile(scr["hist"], self.vq))):
                    scr["flag"].append(b_)
                scr["hist"].append(s_)
                scr["b"] = b_ + step

        alarms, silent = [], []
        ntest = nrej = 0
        t = nb + gap
        while t + n + m <= T:
            c = t + n
            Rt = Z_all[t:t + n][keepR]
            DRR = gpu.sq_dists_t(Rt)
            Rw = (Rt - cm) @ Wm if stats else None
            streak = 0
            done = False
            while c + m <= T:
                Ct = Z_all[c:c + m][keepC]
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = gpu.torch.cat([gpu.torch.cat([DRR, RC], dim=1),
                                    gpu.torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                extra = self._extras(stats, Rw, (Ct - cm) @ Wm) if stats else None
                p = gtest.pvalue(D2, kR, kC, rng, extra=extra)["p"]
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(p)
                streak = streak + 1 if p <= alpha else 0
                ntest += 1
                nrej += int(p <= alpha)
                if streak >= r:
                    screen_upto(c + m)
                    lo = c - int(round(self.back * m))
                    # relevance is demanded only of a stream that keeps rejecting: the number of
                    # rejections among all tests so far is above what the level allows (binomial tail)
                    busy = self.gate is None or (ntest >= self.vk0 and binom.sf(nrej - 1, ntest, alpha) < self.gate)
                    ok = (not busy) or any(lo < e <= c + m - w for e in scr["flag"])
                    if ok:
                        alarms.append(c + m - 1)
                        t = c + m
                        done = True
                        break
                    if self.restart == "refresh":
                        silent.append(c + m - 1)
                        t = c + m
                        done = True
                        break
                c += m
            if not done:
                break
        self.silent_ = silent
        self.flags_ = list(scr["flag"])
        return np.asarray(alarms, dtype=np.int64)
