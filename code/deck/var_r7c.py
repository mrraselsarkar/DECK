"""DECK3 with a change-size screen in the regimes without a resolved long-range dependence (r7c).

Diagnosis (experiments/r7c_diag.py, devreal): on streams whose documented drifts are resets inside a
continuing slow trend (temperature ramps), the test rejects every few thousand samples because the
trend itself is a change of the law.  Those rejections are correct as tests of equality, but they are
not what the documented drift is: a reset moves adjacent windows 10 to 40 times further apart than the
background of the same stream, a slow trend does not.

Change: the relevance screen of DECK3's regime 2 (``veto``, after Dette and Wied, JRSS-B 2016, 'relevant
differences') is switched on in regimes 0 and 1 as well, on the standardized features (no AR filter, vp = 0),
with windows of the regime's own geometry: vn = n, vm = m (default) so no new window sizes enter.  A
rejection becomes an alarm only if an adjacent-window effect size at a boundary in the current or the
previous window exceeds scr_k times the scr_q-quantile of the effect sizes at all earlier boundaries of
the stream (>= scr_k0 of them).  A discarded rejection resets the run count and keeps the reference.

Guarantee: every alarm is a rejection of the unchanged exact permutation test (and with r = 2 the
last r windows were all rejected and screened), so the alarm set is a subset of the alarm set of DECK3
for the same reference and restart; the first alarm after a restart cannot precede the first alarm of
the unscreened rule, whose expected time is >= A (Corollary 'screened alarms').  scr = None gives the
alarms of DECK3 exactly (same random draws).  The screen uses no labels.

``scr`` keys: regimes (default [0, 1]), vn, vm (None: n, m of the geometry), vstep (0.25), vq (0.85),
vk (1.5), vk0 (8), vback (default r, the number of consecutive rejections an alarm needs).  Regime 2 keeps its own veto.
CPU parts: bookkeeping and the burn-in profile; all tests and screens run on the GPU (CUDA required).
Only lag = None (fixed reference) is supported.
"""
from __future__ import annotations

import copy
import math
from typing import List

import numpy as np
import torch

from . import gpu
from .core import BlockPermMMDTest, choose_blocks, dependence_profile
from .var_v3 import DECK3, V3_KEYS, VETO_KEYS, FILT_KEYS, _AggPerm, ar_sieve


class DECK3R7C(DECK3):
    name = "DECK3R7C"

    def __init__(self, scr=None, **kw):
        self.scr = dict(scr) if scr else None
        super().__init__(**kw)

    def _make_screen(self, X, enc0, Bs, nb, n, m, sc, ar=None):
        """Adjacent-window effect-size screen.  ar: AR coefficients (p, D) or None for the raw features."""
        pv = 0
        phi_v = None
        if ar is not None:
            phi_v = ar
            pv = phi_v.shape[0]

        def resid_v(a0, a1):
            Z = gpu.to_dev(enc0(X[a0 - pv:a1]))
            R = Z[pv:].clone()
            for k_ in range(1, pv + 1):
                R -= Z[pv - k_:Z.shape[0] - k_] * phi_v[k_ - 1][None, :]
            return R
        Bv = resid_v(pv, nb)
        mu_v = Bv.mean(0)
        sd_v = Bv.std(0)
        sd_v = torch.where(sd_v > 1e-8, sd_v, torch.ones_like(sd_v))
        vn = int(sc.get("vn") or n)
        vm = int(sc.get("vm") or m)
        v = dict(n=vn, m=vm, step=max(1, int(round(float(sc.get("vstep") or 0.25) * vm))),
                 q=float(sc.get("vq") or 0.85), k=float(sc.get("vk") or 1.5),
                 k0=int(sc.get("vk0") or 8), back=float(sc.get("vback") or max(1, getattr(self, "r_", 1))),
                 c=pv + vn, hist=[], exc=[],
                 tb=gpu.TorchBlockPerm(BlockPermMMDTest(b=1, bw_mults=self.bw_mults, gap=0)))

        def screen_upto(t_avail):
            while v["c"] + v["m"] <= t_avail:
                c_ = v["c"]
                P_ = (resid_v(c_ - v["n"], c_ + v["m"]) - mu_v[None, :]) / sd_v[None, :]
                k_ = v["n"] + v["m"]
                Ms_, r_, tot_ = v["tb"].kernel_blocks(gpu.sq_dists_t(P_), k_, None)
                s_ = float(torch.max(v["tb"]._stats(Ms_, r_, tot_, np.arange(v["n"], k_)[None, :], k_,
                                                    float(v["n"]), float(v["m"]))[:, 0]))
                thr_ = (v["k"] * max(0.0, float(np.quantile(v["hist"], v["q"])))
                        if len(v["hist"]) >= v["k0"] else float("inf"))
                if s_ > thr_:
                    v["exc"].append(c_)
                v["hist"].append(s_)
                v["c"] = c_ + v["step"]
        v["upto"] = screen_upto
        return v, pv

    def run(self, X, y=None, seed: int = 0):
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        if self.encoder is not None or self.prewhiten:
            raise ValueError("DECK3R7C: no encoder and no prewhitening")

        def enc0(A):
            return (A - mu) / sd

        Bs = enc0(B)
        prof = dependence_profile(Bs, pooled=self.pooled)
        br, gr = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
        if self.block == "auto":
            b, gap = br, gr
        else:
            b, gap = int(self.block), int(self.gap)
        un = self.unresolved(prof, nb)
        if br == 1:
            regime, cfg = 0, None
        elif un and self.ld:
            regime, cfg = 2, self.ld
        else:
            regime, cfg = 1, self.dep3
        b_reg = br
        self.profile_, self.unres_, self.branch_ = prof, bool(un), regime
        self.branch2_, self.pfilt_ = regime, 0
        veto = None
        ar_v = None
        if regime == 2 and cfg and cfg.get("veto"):
            pv = int(cfg.get("vp") or 1)
            phi_v = ar_sieve(Bs, pv)
            nzv = torch.nonzero(phi_v.abs().sum(1) > 0)
            pv = int(nzv.max()) + 1 if nzv.numel() else 0
            ar_v = phi_v[:pv]
            self.pfilt_ = pv
        if cfg and (veto is not None or ar_v is not None):
            cfg = {k_: v_ for k_, v_ in cfg.items() if k_ not in VETO_KEYS}
        elif cfg:
            cfg = {k_: v_ for k_, v_ in cfg.items() if k_ not in FILT_KEYS}
        C = copy.copy(self)
        if cfg:
            for k, v in cfg.items():
                setattr(C, k, v)
        stats = tuple(s for s in str(C.stats or "").split(",") if s)
        if C.lag is not None:
            raise ValueError("DECK3R7C: lag must be None")
        kR, kC, n, m = C.geometry(b, gap)
        r = (2 if b_reg == 1 else 1) if C.run_rule == 0 else int(C.run_rule)
        C.r_ = r
        if self.block == "auto" and gap > 0 and self.r_used > 1:
            _, g1 = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=1.0, b_max=self.b_max)
            for ru in range(int(self.r_used), 0, -1):
                b, gap = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=float(ru), b_max=self.b_max)
                kR, kC, n, m = C.geometry(b, gap)
                if ru == 1 or (gap >= g1 and math.comb(kR + kC, kC) >= math.ceil(20.0 / C.level(n, m, 0))):
                    break
            self.r_used_ = ru
        alpha = C.level(n, m, 0)
        step_s = m
        self.r_ = r
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot, h=self.h,
                                p_max=p_max, gap=gap)
        gtest = _AggPerm(test, rel=0.0, rel_idx=[], adaptive=False)
        # screen: regime 2 keeps the DECK3 veto (AR(1) residuals, vn/vm from cfg); regimes in scr use raw features
        if ar_v is not None:
            sc = {k_: self.ld.get(k_) for k_ in ("vn", "vm", "vstep", "vq", "vk", "vk0", "vback")}
            sc["vn"] = sc["vn"] or 600
            sc["vm"] = sc["vm"] or 300
            sc["vstep"] = sc["vstep"] or 0.5
            veto, _ = self._make_screen(X, enc0, Bs, nb, n, m, sc, ar=ar_v)
        elif self.scr is not None and regime in self.scr.get("regimes", [0, 1]):
            veto, _ = self._make_screen(X, enc0, Bs, nb, n, m, self.scr)
        self.scr_active_ = veto is not None
        Wm = cm = None
        if stats:
            Wm, cm = self._whitener(Bs)
        keepR = np.tile(np.arange(b) < (b - gap), kR)
        keepC = np.tile(np.arange(b) < (b - gap), kC)
        self.b_, self.gap_, self.n_, self.m_, self.alpha_, self.L_ = b, gap, n, m, alpha, 0
        self.device_ = gpu.run_info()["device"]
        self.trace_ = {"t": [], "p": [], "stat": [], "s": []}
        self.n_rej_, self.n_disc_ = 0, 0
        alarms: List[int] = []
        t = nb + gap
        while t + n + m <= T:
            c = t + n
            alarmed = False
            streak = 0
            Rt = DRR = Rw = None
            while c + m <= T:
                if Rt is None:
                    Rt = gpu.to_dev(enc0(X[t:t + n])[keepR])
                    DRR = gpu.sq_dists_t(Rt)
                    Rw = (Rt - cm) @ Wm if stats else None
                Ct = gpu.to_dev(enc0(X[c:c + m])[keepC])
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([DRR, RC], dim=1),
                                torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                extra = self._extras(stats, Rw, (Ct - cm) @ Wm) if stats else None
                out = gtest.pvalue(D2, kR, kC, rng, extra=extra)
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(out["p"])
                self.trace_["stat"].append(out["t"])
                self.trace_["s"].append(out.get("s", float("nan")))
                rej = out["p"] <= alpha
                if rej and veto is not None:
                    self.n_rej_ += 1
                    veto["upto"](c + m)
                    lo_ = max(c - int(round(veto["back"] * m)), t + veto["n"] - 1)
                    rej = any(lo_ < e_ <= c + m - veto["m"] for e_ in veto["exc"])
                    self.n_disc_ += int(not rej)
                streak = streak + 1 if rej else 0
                if streak >= r:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += step_s
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
