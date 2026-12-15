"""DECK-R7e: discard decision of the regime-0 rejections (round 2).  Work in progress docstring, see end.

Regime 0 (burn-in without serial dependence) runs the unchanged fixed-reference test of DECK3 (same
reference, windows, level, aggregate statistic, run rule).  Regimes 1 and 2 call DECK3.run unchanged.
Every alarm is a streak of rejections of that test, and a policy may only discard a streak, so the
run-length bound is kept.  ``trace=True`` stores, for every streak (candidate), the quantities used to
design the policy in ``self.cands_``.

CPU parts: window bookkeeping, quantiles; kernel work on the GPU (CUDA required via DECK3).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import gpu
from .core import BlockPermMMDTest, choose_blocks, dependence_profile
from .var_v3 import DECK3, _AggPerm
from .var_r7b import DECKR7b


class DECKR7e(DECKR7b):
    name = "DECK-R7e"

    def __init__(self, pol: str = "none", trace: bool = False, w: int = 400, kappa: float = 3.0,
                 vn: int = 800, vm: int = 400, nmin: int = 0, **kw):
        kw.setdefault("gate", None)
        kw.setdefault("vk", 1.5)
        super().__init__(**kw)
        self.pol = str(pol)
        self.trace = bool(trace)
        self.w = int(w)
        self.kappa = float(kappa)
        self.vn, self.vm = int(vn), int(vm)
        self.nmin = int(nmin)

    # ---- effect sizes -----------------------------------------------------------------
    def _eff(self, A, B):
        return self._effect(A, B)

    def run(self, X, y=None, seed: int = 0):
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        regime, prof, b_reg, b, gap, cfg, Bs, mu, sd = self._decide(X, nb)
        if regime != 0:
            self.state_ = "inactive"
            return DECK3.run(self, X, y, seed)
        self.state_ = "active"
        rng = np.random.default_rng(seed)
        self.profile_ = prof
        self.branch_ = regime
        self.branch2_ = regime
        self.pfilt_ = 0
        C = copy.copy(self)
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
        Z = gpu.to_dev((X - mu) / sd)
        self.Z_ = Z
        self.cands_ = []
        alarms = []
        t = nb + gap
        pol = self.pol
        st = self._policy_init(T, nb, m, n)
        prev_ref = (0, nb)
        while t + n + m <= T:
            c = t + n
            Rt = Z[t:t + n][keepR]
            DRR = gpu.sq_dists_t(Rt)
            Rw = (Rt - cm) @ Wm if stats else None
            streak = 0
            done = False
            path = []
            while c + m <= T:
                Ct = Z[c:c + m][keepC]
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = gpu.torch.cat([gpu.torch.cat([DRR, RC], dim=1),
                                    gpu.torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                extra = self._extras(stats, Rw, (Ct - cm) @ Wm) if stats else None
                o = gtest.pvalue(D2, kR, kC, rng, extra=extra)
                p = o["p"]
                path.append((c, p, o["t"]))
                streak = streak + 1 if p <= alpha else 0
                if streak >= r:
                    info = dict(t=t, c=c, n=n, m=m, alpha=alpha, path=list(path), prev_ref=prev_ref,
                                T=T, nb=nb, gap=gap, nalarm=len(alarms))
                    ok = self._decide_policy(st, info, pol)
                    if self.trace:
                        f = dict(info)
                        f.pop("path")
                        f["ok"] = bool(ok)
                        f["pmin_prev"] = min([q for _, q, _ in path[:-1]] or [1.0])
                        f["ps"] = [q for _, q, _ in path]
                        f["ts"] = [q for _, _, q in path]
                        f.update(self._features(info))
                        self.cands_.append(f)
                    if ok:
                        alarms.append(c + m - 1)
                        prev_ref = (t, t + n)
                        t = c + m
                        done = True
                        break
                    streak = 0
                c += m
            if not done:
                break
        return np.asarray(alarms, dtype=np.int64)

    # ---- policies -------------------------------------------------------------------------
    def _policy_init(self, T, nb, m, n):
        return {"b": self.vn, "hist": [], "ratio": [], "bs": []}

    def _screen_upto(self, st, t_avail):
        Z = self.Z_
        vn, vm = self.vn, self.vm
        step = max(1, int(round(self.vstep * vm)))
        while st["b"] + vm <= t_avail:
            b_ = st["b"]
            s_ = self._effect(Z[b_ - vn:b_], Z[b_:b_ + vm])
            if len(st["hist"]) >= self.vk0:
                q = max(0.0, float(np.quantile(st["hist"], self.vq)))
                r_ = s_ / q if q > 0 else float("inf")
            else:
                r_ = 0.0
            st["bs"].append(b_)
            st["ratio"].append(r_)
            st["hist"].append(s_)
            st["b"] = b_ + step

    def _screen_ratio(self, st, info):
        """Largest ratio of the adjacent-window effect size to the vq-quantile of its history over the
        boundaries in (max(c - m, t + vn - 1), c + m - vm]."""
        c, t, m = info["c"], info["t"], info["m"]
        self._screen_upto(st, c + m)
        lo = max(c - m, t + self.vn - 1)
        bs = np.asarray(st["bs"])
        rt = np.asarray(st["ratio"])
        sel = (bs > lo) & (bs <= c + m - self.vm)
        return float(rt[sel].max()) if sel.any() else 0.0

    def _decide_policy(self, st, info, pol):
        if pol == "none":
            return True
        age = info["c"] - max(info["t"], st.get("last", 0))   # since the restart or the last discarded streak
        if pol == "screen":
            return self._screen_ratio(st, info) > self.vk
        if pol == "age":
            # young reference (a rejection within kappa test spans of the restart): sharpness demanded
            if age > self.kappa * (info["n"] + info["m"]) or info["nalarm"] < self.nmin:
                return True
            ok = self._screen_ratio(st, info) > self.vk
            if not ok:
                st["last"] = info["c"]
            return ok
        if pol == "agen":
            # as "age" with the span of the nominal sizes (used samples) n0 + m0 of the test
            if age > self.kappa * (self.n0 + self.m0) or info["nalarm"] < self.nmin:
                return True
            ok = self._screen_ratio(st, info) > self.vk
            if not ok:
                st["last"] = info["c"]
            return ok
        if pol == "run2":
            # a rejection is screened when this reference lifetime and the previous one (restart to
            # streak, or streak to streak after a discard) are both within kappa test spans
            A = self.kappa * (info["n"] + info["m"])
            pd_ = st.get("pd", float("inf"))
            st["pd"] = age
            if age > A or pd_ > A:
                return True
            ok = self._screen_ratio(st, info) > self.vk
            if not ok:
                st["last"] = info["c"]
            return ok
        raise ValueError(pol)

    def _features(self, info):
        """Quantities at the moment of a candidate (trace only)."""
        Z = self.Z_
        t, c, n, m = info["t"], info["c"], info["n"], info["m"]
        w = self.w
        f = {}
        e = self._eff
        f["e_RC"] = e(Z[t:t + n], Z[c:c + m])
        f["e_adj"] = e(Z[c - w:c], Z[c:c + w]) if c - w >= 0 else float("nan")
        f["e_adj2"] = e(Z[c - 2 * w:c], Z[c:c + w]) if c - 2 * w >= 0 else float("nan")
        f["e_pre"] = e(Z[c - 2 * w:c - w], Z[c - w:c]) if c - 2 * w >= 0 else float("nan")
        f["e_lag2"] = e(Z[c - 2 * w:c - w], Z[c:c + w]) if c - 2 * w >= 0 else float("nan")
        h = n // 2
        f["e_Rh"] = e(Z[t:t + h], Z[t + h:t + 2 * h])
        hc = m // 2
        f["e_Ch"] = e(Z[c:c + hc], Z[c + hc:c + 2 * hc])
        f["e_RCa"] = e(Z[t:t + n], Z[c:c + hc])
        f["e_RCb"] = e(Z[t:t + n], Z[c + hc:c + 2 * hc])
        a, bb = info["prev_ref"]
        f["e_prev"] = e(Z[a:bb], Z[t:t + n]) if bb > a else float("nan")
        f["age"] = c - t
        return f
