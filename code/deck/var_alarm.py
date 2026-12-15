"""DECK with overlapping current windows and a strong-or-repeated alarm rule.

Same statistic and block-permutation calibration as deck.core.DECK (exact per test); only the
test cadence and the alarm rule change.

Cadence.  A test is run every s = (kC // q) blocks (q = 1 reproduces DECK) on the last kC blocks.
Two tests whose windows are q tests apart are disjoint.  Let the tests after a restart be
1, 2, ...; split them into the q phase classes c = 0..q-1 (tests c+1, c+1+q, ...).  The windows
of one class are disjoint, so a class behaves like DECK's own test sequence.

Alarm rules (per test j, p_j the Besag-Clifford p-value, weak level a_w, strong level a_s <= a_w):
  single : alarm if p_j <= a   (a_s = a_w = a)                                  [r = 1]
  pair   : alarm if p_j <= a and p_{j-q} <= a (adjacent disjoint windows)       [r = 2]
  sor    : strong-or-repeated: alarm if p_j <= a_s, or p_j <= a_w and p_{j-q} <= a_w.
All three are the one rule "S or (W and previous-disjoint W)" with (a_s, a_w) = (a, a), (0, a), (a_s, a_w).
An alarm of the rule lies inside one class, so T = min_c T_c with T_c the alarm test of class c.

ARL bound (the same assumption as DECK's r = 2 level: given R the p-values of disjoint windows
are independent and each is super-uniform).  For one class the rule is a two-state chain
(0: last p not weak, 1: last p weak not strong); its survival S(j) = P(no alarm in j tests) obeys
  p0' = (1 - a_w)(p0 + p1),   p1' = (a_w - a_s) p0,    S(j) = p0 + p1,   alarm mass a_s p0 + a_w p1.
Class c holds j_c(k) = floor(k/q) + [c < k mod q] of the first k tests, so by Frechet (union bound
over the q classes, no independence between classes is used)
  P(T > k) >= max(0, 1 - sum_c (1 - S(j_c(k)))),    E[T] = sum_{k>=0} P(T > k).
Test T is at sample n + m + s (T - 1) after the restart, hence
  ARL >= n + m + s (E[T] - 1)  =: ARL_bound(a_s, a_w).
For q = 1 this is exact: single gives n + m/a, pair gives n + m (a^-1 + a^-2), as in DECK.level.
The level is the largest a with ARL_bound >= arl0.  For sor, a_s is the single level for the
budget rho * arl0 (so the strong part alone would have ARL rho times larger) and a_w the largest
level such that the combination meets arl0.  The smallest positive level sets p_max = 20/a_min so the
p-value floor h/p_max stays below it.
"""
from __future__ import annotations

import copy
import math
from typing import List, Optional

import numpy as np

from . import gpu
from .core import DECK, BlockPermMMDTest, choose_blocks, dependence_profile

try:
    import torch  # noqa: F401
except Exception:  # pragma: no cover
    torch = None


def _survival(a_s: float, a_w: float, J: int) -> np.ndarray:
    S = np.empty(J + 2)
    p0, p1 = 1.0, 0.0
    S[0] = 1.0
    for j in range(1, J + 2):
        p0, p1 = (1.0 - a_w) * (p0 + p1), (a_w - a_s) * p0
        S[j] = p0 + p1
    return S


def expected_tests_lb(a_s: float, a_w: float, q: int, J: int) -> float:
    """Lower bound of E[T] (number of tests to the first alarm), truncated at J tests per class."""
    S = _survival(a_s, a_w, J)
    k = np.arange(0, q * J)
    lo, rem = k // q, k % q
    tot = rem * (1.0 - S[lo + 1]) + (q - rem) * (1.0 - S[lo])
    return float(np.maximum(0.0, 1.0 - tot).sum())


def arl_bound(a_s, a_w, q, n, m, s, horizon) -> float:
    J = int(min(max(horizon / max(s, 1) / max(q, 1) * 2 + 20, 50), 60000))
    return n + m + s * (expected_tests_lb(a_s, a_w, q, J) - 1.0)


def solve_level(rule: str, arl0: float, q: int, n: int, m: int, s: int, rho: float = 3.0):
    """Return (a_s, a_w) with ARL_bound >= arl0 (largest a_w), levels capped at 0.5."""
    if arl0 <= n + m:
        return 0.5, 0.5
    H = 3.0 * arl0

    def bis(f):  # largest x in (1e-9, 0.5] with f(x) >= arl0, f decreasing in x
        lo, hi = 1e-9, 0.5
        if f(hi) >= arl0:
            return hi
        for _ in range(45):
            mid = math.sqrt(lo * hi)
            if f(mid) >= arl0:
                lo = mid
            else:
                hi = mid
        return lo

    if rule == "single":
        a = bis(lambda x: arl_bound(x, x, q, n, m, s, H))
        return a, a
    if rule == "pair":
        a = bis(lambda x: arl_bound(0.0, x, q, n, m, s, H))
        return 0.0, a
    if rule == "sor":
        a_s = solve_level_single(rho * arl0, q, n, m, s)
        a_s = min(a_s, 0.5)
        a_w = bis(lambda x: arl_bound(a_s, max(x, a_s), q, n, m, s, H))
        return a_s, max(a_w, a_s)
    raise ValueError(rule)


def solve_level_single(arl0, q, n, m, s):
    lo, hi = 1e-9, 0.5
    H = 3.0 * arl0
    if arl_bound(hi, hi, q, n, m, s, H) >= arl0:
        return hi
    for _ in range(45):
        mid = math.sqrt(lo * hi)
        if arl_bound(mid, mid, q, n, m, s, H) >= arl0:
            lo = mid
        else:
            hi = mid
    return lo


class DECKVar(DECK):
    """DECK with overlap factor q (q0 on g = 0 streams, q1 on g > 0 streams) and rule0 in
    {'auto', 'single', 'pair', 'sor'} on g = 0 streams ('auto': pair, as DECK's dependence switch).
    On g > 0 streams the rule is single.  rho: strong-part budget ratio of 'sor'."""
    name = "DECKVar"

    def __init__(self, q0: int = 1, q1: int = 1, rule0: str = "auto", rho: float = 3.0, **kw):
        super().__init__(**kw)
        self.q0, self.q1, self.rule0, self.rho = int(q0), int(q1), rule0, float(rho)

    def run(self, X: np.ndarray, y: Optional[np.ndarray] = None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        if self.encoder is not None or self.prewhiten:
            raise NotImplementedError("DECKVar supports the plain standardised features only")

        def encw(a, e):
            return (X[a:e] - mu) / sd

        prof = dependence_profile((B - mu) / sd, pooled=self.pooled)
        self.profile_ = prof
        b_gap, _ = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        self.branch_ = 0 if b_gap == 1 else 1
        C = self
        if self.dep and self.branch_ == 1:
            C = copy.copy(self)
            for k, v in self.dep.items():
                setattr(C, k, v)
        if self.block in ("auto", "pw"):
            b, gap = choose_blocks(prof, rule="gap" if self.block == "auto" else "pw",
                                   c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        else:
            b, gap = int(self.block), self.gap
        kR, kC, n, m = C.geometry(b, gap)
        if C.run_rule == 0:
            r = 2 if b_gap == 1 else 1
        else:
            r = int(C.run_rule)
        if self.branch_ == 0:
            q_req = self.q0
            rule = {"auto": "pair" if r == 2 else "single"}.get(self.rule0, self.rule0)
        else:
            q_req = self.q1
            rule = "single" if r == 1 else "pair"
        # step in blocks; q = number of tests between two disjoint windows
        sb = max(1, kC // max(1, q_req))
        q = int(math.ceil(kC / sb))
        s = sb * b
        if C.alpha is not None:
            a_s = a_w = float(C.alpha)
            if rule == "pair":
                a_s = 0.0
        else:
            a_s, a_w = solve_level(rule, C.arl0, q, n, m, s, self.rho)
        a_min = min(x for x in (a_s, a_w) if x > 0)
        p_max = self.p_max or int(max(999, math.ceil(20.0 / a_min) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot,
                                h=self.h, p_max=p_max, gap=gap)
        keep_in_block = np.arange(b) < (b - gap)
        keep_R = np.tile(keep_in_block, (n // b))
        keep_C = np.tile(keep_in_block, kC)
        gtest = gpu.TorchBlockPerm(test)
        self.device_ = gpu.run_info()["device"]
        self.b_, self.n_, self.m_, self.s_, self.q_, self.rule_ = b, n, m, s, q, rule
        self.a_s_, self.a_w_, self.alpha_ = a_s, a_w, a_w
        self.arl_bound_ = arl_bound(a_s, a_w, q, n, m, s, 3.0 * C.arl0)
        self.trace_ = {"t": [], "p": []}
        alarms: List[int] = []
        t = nb + gap
        while t + n + m <= T:
            re = t + n
            R = encw(t, re)[keep_R]
            Rt = gpu.to_dev(R)
            DRR = gpu.sq_dists_t(Rt)
            c = re
            weak: List[bool] = []
            alarmed = False
            while c + m <= T:
                Cw = encw(c, c + m)[keep_C]
                Ct = gpu.to_dev(Cw)
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([DRR, RC], dim=1),
                                torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                out = gtest.pvalue(D2, n // b, kC, rng)
                p = out["p"]
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(p)
                w = p <= a_w
                hit = (a_s > 0 and p <= a_s) or (w and len(weak) >= q and weak[-q])
                weak.append(w)
                if hit:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += s
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
