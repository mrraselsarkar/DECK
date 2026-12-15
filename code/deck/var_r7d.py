"""DECK with a relevance screen that is ACTIVATED by early rejections (r7d; regime 0 only).

Copy of var_r7a.DECK3R with an activation rule.  Regimes 1 and 2 and every stream without an early
rejection run the code path of DECK3, so their alarms are identical to the current DECK.

Rule (v0 options).  The unchanged test of DECK3 runs with its restarts.  When r consecutive rejections
(an event) occur at L = (alarm step - restart) <= act_L samples after a restart, i.e. the fixed reference went
stale within act_L samples (earliest possible event: n + r*m = 1,600; act_L = 2,000 is the first two
opportunities), the event is checked for sharpness: the adjacent-window effect size s_b (unbiased Gaussian
MMD^2 of windows vn/vm, bandwidth maximum, step vstep*vm) must have a flagged boundary (s_b > vk_a times the
vq-quantile of all earlier s_b, at least vk0 of them) in every one of the r windows of the event.  A sharp
event is an alarm as in DECK3.  A non-sharp early event is discarded and the stretch up to the next restart is
screened: the reference is kept (stale) and an alarm needs r consecutive rejections each with a boundary
flagged at the stricter factor vk (>= vk_a) in its window (var_r7a rule).  Events after act_L samples are
alarms without any screen.  Idea: relevance of a change instead of significance (Dette and Wied, JRSS B 2016,
"Detecting relevant changes in time series models"), applied only where the data say the fixed reference is
no longer a reference (timing of the first rejection), abrupt versus gradual drift (Gama et al., ACM Comput.
Surv. 2014), kernel effect size (Gretton et al., JMLR 2012).

Guarantee.  Every alarm is the r-th consecutive rejection of the unchanged exact test (level and run-length
bound of DECK3.level).  The activation is a deterministic function of past data and the screen only
suppresses alarms, so the first alarm is later than or equal to the first alarm of DECK3 run on the same
reference and E[first alarm | null] >= arl0; later restarts start from a fresh reference as in DECK3.
The screen consumes no random numbers, so a stream with no activation has exactly the alarms of DECK3.
CPU parts: bookkeeping; every kernel computation runs on the GPU (CUDA required via DECK3).
"""
from __future__ import annotations

import copy
import math
from typing import List, Optional

import numpy as np
import torch

from . import gpu
from .core import BlockPermMMDTest, dependence_profile, choose_blocks, scan_level
from .var_v3 import DECK3, ar_sieve, _AggPerm, VETO_KEYS, FILT_KEYS


class DECK7d(DECK3):
    name = "DECK7d"

    def __init__(self, v0: Optional[dict] = None, **kw):
        super().__init__(**kw)
        self.v0 = dict(v0) if v0 else None

    # -- main loop ----------------------------------------------------------------------
    def run(self, X, y=None, seed: int = 0):
        if self.prewhiten:
            raise ValueError("DECK3 has no prewhitening")
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        # optional fixed linear encoder after the scaling (as in DECK v2): random projection or PCA,
        # both fixed on the burn-in; pretrained encoders are applied upstream (X is the embedding)
        W = None
        if isinstance(self.encoder, str) and self.encoder.startswith("rp:"):
            d_ = int(self.encoder.split(":")[1])
            W = np.random.default_rng(10_000 + seed).standard_normal((D, d_)) / math.sqrt(d_)
        elif isinstance(self.encoder, str) and self.encoder.startswith("pca:"):
            d_ = int(self.encoder.split(":")[1])
            B0 = (B - mu) / sd
            _, _, Vt = torch.linalg.svd(gpu.to_dev(B0 - B0.mean(0)), full_matrices=False)
            W = Vt.cpu().numpy()[:min(d_, Vt.shape[0])].T
        elif self.encoder is not None:
            raise ValueError(f"unknown encoder {self.encoder}")

        def enc0(A):
            A = (A - mu) / sd
            return A @ W if W is not None else A

        Bs = enc0(B)

        def decide(Bs_, N_):
            prof_ = dependence_profile(Bs_, pooled=self.pooled)
            # the regime always follows the gap rule; the block ablations change the test blocks alone
            br, gr = choose_blocks(prof_, rule="gap", c_gap=self.c_gap, r_used=self.r_used,
                                   b_max=self.b_max)
            if self.block == "auto":
                b_, g_ = br, gr
            elif self.block == "pw":
                b_, g_ = choose_blocks(prof_, rule="pw", c_gap=self.c_gap, r_used=self.r_used,
                                       b_max=self.b_max)
            else:
                b_, g_ = int(self.block), int(self.gap)
            un = self.unresolved(prof_, N_)
            if br == 1:
                reg_, cfg_ = 0, None
            elif un and self.ld:
                reg_, cfg_ = 2, self.ld
            else:
                reg_, cfg_ = 1, self.dep3
            return prof_, br, b_, g_, un, reg_, cfg_

        prof, b_reg, b, gap, unres, regime, cfg = decide(Bs, nb)
        self.profile_ = prof
        self.unres_ = bool(unres)
        self.branch_ = regime
        # Unresolved regime with ``filt``: an autoregressive sieve of every feature is fitted on the
        # burn-in and the stream is replaced by its residuals (the innovations), scaled on the burn-in.
        # The filter is a fixed causal map of the last filt_p + 1 samples, so a stationary stream
        # stays stationary and the whole procedure (profile, regime, blocks, level) is applied to the
        # residual stream as to any other stream.  A residual stream that is still unresolved keeps
        # the configuration of the unresolved regime.
        self.branch2_ = regime
        self.pfilt_ = 0
        encF = None
        gfloor = 0
        # Relevance screen of the unresolved regime (``veto``).  The test of the regime is unchanged.
        # A rejection becomes an alarm when a screen on the innovations of the stream also flags a
        # change that is large for this stream; otherwise the rejection is discarded and monitoring
        # goes on with the same reference.  Screen: an autoregressive filter of every feature, fitted
        # on the burn-in, turns the stream into residuals; adjacent windows of vn and vm residuals
        # slide with step vstep * vm; the effect size is the largest unbiased Gaussian MMD^2 over the
        # bandwidths; a boundary is flagged when its effect size exceeds vk times the vq-quantile of
        # the effect sizes of all earlier boundaries (at least vk0 of them).  Every alarm is a
        # rejection of the unchanged test at that step, so the first alarm cannot come before the
        # first rejection and the run-length bound of the test carries over; no property of the
        # estimated filter enters the bound.
        veto = None
        vcfg = cfg if regime == 2 else (self.v0 if (self.v0 and regime in self.v0.get("regs", (0,))) else None)
        if vcfg and vcfg.get("veto"):
            pv = int(vcfg.get("vp", 1 if regime == 2 else 0))
            phi_v = ar_sieve(Bs, pv)
            nzv = torch.nonzero(phi_v.abs().sum(1) > 0)
            pv = int(nzv.max()) + 1 if nzv.numel() else 0
            phi_v = phi_v[:pv]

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
            vn, vm = int(vcfg.get("vn") or 600), int(vcfg.get("vm") or 300)
            veto = dict(n=vn, m=vm, step=max(1, int(round(float(vcfg.get("vstep") or 0.5) * vm))),
                        q=float(vcfg.get("vq") or 0.85), k=float(vcfg.get("vk") or 1.5),
                        k0=int(vcfg.get("vk0") or 8), back=float(vcfg.get("vback") or 1.0),
                        c=pv + vn, hist=[], exc=[], exc_a=[],
                        tb=gpu.TorchBlockPerm(BlockPermMMDTest(b=1, bw_mults=self.bw_mults, gap=0)))
            self.pfilt_ = pv

            def eff_of(P_):
                k_ = veto["n"] + veto["m"]
                Ms_, r_, tot_ = veto["tb"].kernel_blocks(gpu.sq_dists_t(P_), k_, None)
                return float(torch.max(veto["tb"]._stats(Ms_, r_, tot_, np.arange(veto["n"], k_)[None, :], k_,
                                                         float(veto["n"]), float(veto["m"]))[:, 0]))

            # Event-level activation: act_L (largest period, in samples, for which the screen is demanded),
            # act_K (number of earlier events that were short and not sharp before the screen is demanded)
            veto["act_L"] = None if vcfg.get("act_L") is None else int(vcfg["act_L"])
            veto["act_K"] = int(vcfg.get("act_K", 0))
            veto["act_T"] = None if vcfg.get("act_T") is None else int(vcfg["act_T"])
            veto["cnt"] = 0
            veto["k_a"] = float(vcfg.get("vk_a") or veto["k"])    # sharpness factor of the activation test

            def screen_upto(t_avail):
                v = veto
                while v["c"] + v["m"] <= t_avail:
                    c_ = v["c"]
                    P_ = (resid_v(c_ - v["n"], c_ + v["m"]) - mu_v[None, :]) / sd_v[None, :]
                    s_ = eff_of(P_)
                    thr_ = (v["k"] * max(0.0, float(np.quantile(v["hist"], v["q"])))
                            if len(v["hist"]) >= v["k0"] else float("inf"))
                    if s_ > thr_:
                        v["exc"].append(c_)
                    if len(v["hist"]) >= v["k0"] and s_ > v["k_a"] * max(0.0, float(np.quantile(v["hist"], v["q"]))):
                        v["exc_a"].append(c_)
                    v["hist"].append(s_)
                    v["c"] = c_ + v["step"]
        if cfg and veto is not None:
            cfg = {k_: v_ for k_, v_ in cfg.items() if k_ not in VETO_KEYS}
        if regime == 2 and cfg and cfg.get("filt"):
            m_cap = int(math.ceil(math.sqrt(nb))) + max(5, int(math.ceil(math.log10(nb))))
            pm = int(cfg.get("filt_p") or m_cap)
            phi = ar_sieve(Bs, pm, ic=str(cfg.get("filt_ic") or "aic"), cap=cfg.get("filt_cap"))
            nz = torch.nonzero(phi.abs().sum(1) > 0)
            pm = int(nz.max()) + 1 if nz.numel() else 0
            phi = phi[:pm]
            self.pfilt_ = pm

            def resid(a0, a1):
                Z = gpu.to_dev(enc0(X[a0 - pm:a1]))
                R = Z[pm:].clone()
                for k_ in range(1, pm + 1):
                    R -= Z[pm - k_:Z.shape[0] - k_] * phi[k_ - 1][None, :]
                return R

            Br = resid(pm, nb)
            mu_r = Br.mean(0)
            sd_r = Br.std(0)
            sd_r = torch.where(sd_r > 1e-8, sd_r, torch.ones_like(sd_r))

            def encF(a0, a1):
                return (resid(a0, a1) - mu_r[None, :]) / sd_r[None, :]

            keep_cfg = dict(cfg) if cfg.get("filt_keep") else None
            raw_blocks = (prof, b_reg, b, gap)
            Bs_raw = Bs
            Bs = encF(pm, nb).cpu().numpy()
            prof, b_reg, b, gap, unres, regime2, cfg = decide(Bs, nb - pm)
            self.profile2_ = prof
            self.branch2_ = regime2
            if keep_cfg is not None and keep_cfg.get("filt_gap") == "raw":
                # The filter is estimated on the burn-in, so the residuals keep the dependence range
                # of the stream at a small amplitude, which a profile of 1,200 residuals cannot
                # resolve.  The blocks and the guard gap therefore follow the profile of the stream
                # itself: a residual is a function of filt_p + 1 consecutive samples, so residual
                # blocks separated by the gap are as far apart as the blocks of the stream.
                prof, b_reg, b, gap = raw_blocks
            # The filter is estimated, so the residuals keep a trace of serial dependence that the
            # profile of 1,200 samples may miss: filt_gmin sets a floor on the guard gap.
            gmin = int(keep_cfg.get("filt_gmin") or 0) if keep_cfg is not None else 0
            if self.block == "auto" and gap < gmin:
                gap = gmin
                b = int(math.ceil(self.r_used * gap)) + gap
                gfloor = gmin
            if keep_cfg is not None:
                cfg = keep_cfg
            if cfg:
                cfg = {k_: v_ for k_, v_ in cfg.items() if k_ not in FILT_KEYS}
        elif cfg:
            cfg = {k_: v_ for k_, v_ in cfg.items() if k_ not in FILT_KEYS}
        C = copy.copy(self)
        if cfg:
            for k, v in cfg.items():
                setattr(C, k, v)
        stats = tuple(s for s in str(C.stats or "").split(",") if s)
        lag = C.lag
        kR, kC, n, m = C.geometry(b, gap)
        if lag is None:
            r = (2 if b_reg == 1 else 1) if C.run_rule == 0 else int(C.run_rule)
            C.r_ = r
            if self.block == "auto" and gap > 0 and self.r_used > 1:
                # Used part of a block.  u = r_used * g keeps more of every block than u = g but
                # leaves fewer blocks to permute.  Take the largest integer multiple (from r_used
                # down) that keeps the gap of the rule (b_max may shorten it) and leaves at least
                # 20 / alpha distinct assignments of blocks to the current side, so that the
                # p-value resolves the level; u = g is the fallback.  The gap is unchanged, so the
                # exactness argument is unchanged.
                _, g1 = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=1.0, b_max=self.b_max)
                for ru in range(int(self.r_used), 0, -1):
                    b, gap = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=float(ru),
                                           b_max=self.b_max)
                    kR, kC, n, m = C.geometry(b, gap)
                    if ru == 1 or (gap >= g1 and
                                   math.comb(kR + kC, kC) >= math.ceil(20.0 / C.level(n, m, 0))):
                        break
                self.r_used_ = ru
            alpha = C.level(n, m, 0)
            L = 0
        else:
            r = 1
            L = int(lag) * m
            # step between two tests of the moving windows, as a share of m; the union bound of
            # scan_level holds for any step s: n + L + s * sum_k (1 - k alpha)_+ >= A
            step_f = float(getattr(C, "step", 1.0) or 1.0)
            step_s = max(1, int(round(step_f * m)))
            alpha = float(C.alpha) if C.alpha is not None else scan_level(C.arl0, n + L, step_s)
            if self.block == "auto" and gap > 0 and self.r_used > 1:
                # used part of a block, as in the fixed-reference branch: the largest multiple
                # u = r g that keeps the gap and leaves at least 20 / alpha assignments of blocks

                def blocks_for(ru_):
                    b_, g_ = choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=float(ru_),
                                           b_max=self.b_max)
                    if g_ < gfloor:
                        g_ = gfloor
                        b_ = int(math.ceil(ru_ * g_)) + g_
                    return b_, g_

                _, g1 = blocks_for(1)
                for ru in range(int(self.r_used), 0, -1):
                    b, gap = blocks_for(ru)
                    kR, kC, n, m = C.geometry(b, gap)
                    L = int(lag) * m
                    step_s = max(1, int(round(step_f * m)))
                    alpha = float(C.alpha) if C.alpha is not None else scan_level(C.arl0, n + L, step_s)
                    if ru == 1 or (gap >= g1 and math.comb(kR + kC, kC) >= math.ceil(20.0 / alpha)):
                        break
                self.r_used_ = ru
        if lag is None:
            step_s = m
        self.r_ = r
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot, h=self.h,
                                p_max=p_max, gap=gap)
        rel = float(getattr(C, "rel", 0.0) or 0.0)
        rel_idx, pos = list(range(len(self.bw_mults))), len(self.bw_mults)
        for s_ in stats:                      # order of _extras: lin, cov one kernel each, wg several
            w = len(self.wg_mults) if s_ == "wg" else 1
            if s_ == "wg":
                rel_idx += list(range(pos, pos + w))
            pos += w
        # Relevance against the stream's own history (unresolved regime): a rejection counts when the
        # effect size also exceeds relk times the relq-quantile of the effect sizes of all earlier
        # tests of this stream, once relk0 of them exist; no alarm is raised before.  The condition
        # removes rejections and never adds one, so the level of every test and the run-length
        # bound are kept.
        relq = getattr(C, "relq", None)
        relk = float(getattr(C, "relk", 1.0) or 1.0)
        relk0 = int(getattr(C, "relk0", 8) or 8)
        relx = bool(getattr(C, "relx", False))      # keep the effect sizes of alarms out of the history
        adaptive = relq is not None
        gtest = _AggPerm(test, rel=rel, rel_idx=rel_idx, adaptive=adaptive)
        self.rel_ = rel
        hist: List[float] = []
        Wm = cm = None
        if stats:
            Wm, cm = self._whitener(Bs)
        keepR = np.tile(np.arange(b) < (b - gap), kR)
        keepC = np.tile(np.arange(b) < (b - gap), kC)
        if encF is not None:
            keepR_t = torch.as_tensor(keepR, device=gpu.device())
            keepC_t = torch.as_tensor(keepC, device=gpu.device())

        def win(a0, a1, keep, keep_t=None):
            if encF is None:
                return gpu.to_dev(enc0(X[a0:a1])[keep])
            return encF(a0, a1)[keep_t]
        self.b_, self.gap_, self.n_, self.m_, self.alpha_, self.L_ = b, gap, n, m, alpha, L
        # Screen and confirm (unresolved regime with ``confirm``).  The test on the residual stream
        # with the relevance condition is a screen: it decides at which steps a change is a candidate.
        # A candidate becomes an alarm when the gapped block-permutation test on the stream itself
        # (standardized features, blocks and guard gap of the stream's own profile) rejects for the
        # windows R = [c - n_c, c) and C = [c, c + m_c) at the same boundary c.  An alarm at a step
        # therefore implies a rejection of the confirming test at that step, whose level solves the
        # union bound over all steps, so the run-length bound rests on the confirming test alone and
        # no property of the estimated filter enters it.
        conf = bool(getattr(C, "confirm", False)) and encF is not None and lag is not None
        n_sched = n
        if conf:
            prof_r = raw_blocks[0]
            Cc = copy.copy(C)
            Cc.n0 = int(getattr(C, "cn0", None) or C.n0)
            Cc.m0 = int(getattr(C, "cm0", None) or C.m0)
            _, g1r = choose_blocks(prof_r, rule="gap", c_gap=self.c_gap, r_used=1.0, b_max=self.b_max)
            for ru_c in range(max(1, int(self.r_used)), 0, -1):
                b_r, g_r = choose_blocks(prof_r, rule="gap", c_gap=self.c_gap, r_used=float(ru_c),
                                         b_max=self.b_max)
                kRi, kCi, n_i, m_i = Cc.geometry(b_r, g_r)
                a_i = scan_level(C.arl0, max(n, n_i) + L, step_s)
                if ru_c == 1 or (g_r >= g1r and math.comb(kRi + kCi, kCi) >= math.ceil(20.0 / a_i)):
                    break
            test_i = BlockPermMMDTest(b=b_r, bw_mults=self.bw_mults, n_pilot=self.n_pilot, h=self.h,
                                      p_max=self.p_max or int(max(999, math.ceil(20.0 / a_i) - 1)), gap=g_r)
            gtest_i = _AggPerm(test_i)
            Wr = cr = None
            if stats:
                Wr, cr = self._whitener(Bs_raw)
            keepRi = np.tile(np.arange(b_r) < (b_r - g_r), kRi)
            keepCi = np.tile(np.arange(b_r) < (b_r - g_r), kCi)
            n_sched = max(n, n_i)
            self.alpha_ = a_i
            self.conf_ = (b_r, g_r, n_i, m_i)
            self.trace_c_ = {"t": [], "p": []}
        self.device_ = gpu.run_info()["device"]
        self.silent_ = []
        self.trace_ = {"t": [], "p": [], "stat": [], "s": []}
        alarms: List[int] = []
        t = nb + (max(gap, g_r) if conf else gap)
        while t + n_sched + L + m <= T:
            c = t + n_sched + L
            alarmed = False
            streak = 0
            scr_on = False          # the screen is demanded for the rest of this period (activated)
            Rt = DRR = Rw = None
            while c + m <= T:
                if Rt is None or lag is not None:
                    a0 = t if lag is None else c - L - n
                    Rt = win(a0, a0 + n, keepR, keepR_t if encF is not None else None)
                    DRR = gpu.sq_dists_t(Rt)
                    Rw = (Rt - cm) @ Wm if stats else None
                Ct = win(c, c + m, keepC, keepC_t if encF is not None else None)
                RC = gpu.cross_sq_dists_t(Rt, Ct)
                D2 = torch.cat([torch.cat([DRR, RC], dim=1),
                                torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                extra = self._extras(stats, Rw, (Ct - cm) @ Wm) if stats else None
                if adaptive:
                    gtest.rel = (relk * max(0.0, float(np.quantile(hist, float(relq))))
                                 if len(hist) >= relk0 else float("inf"))
                out = gtest.pvalue(D2, kR, kC, rng, extra=extra)
                if adaptive and not (relx and out["p"] <= alpha):
                    hist.append(out["s"])
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(out["p"])
                self.trace_["stat"].append(out["t"])
                self.trace_["s"].append(out.get("s", float("nan")))
                rej = out["p"] <= alpha
                m_al = m
                if rej and conf:
                    if c + m_i > T:
                        rej = False
                    else:
                        Rr = gpu.to_dev(enc0(X[c - n_i:c])[keepRi])
                        Cr = gpu.to_dev(enc0(X[c:c + m_i])[keepCi])
                        RCr = gpu.cross_sq_dists_t(Rr, Cr)
                        D2r = torch.cat([torch.cat([gpu.sq_dists_t(Rr), RCr], dim=1),
                                         torch.cat([RCr.T, gpu.sq_dists_t(Cr)], dim=1)], dim=0)
                        ex_r = self._extras(stats, (Rr - cr) @ Wr, (Cr - cr) @ Wr) if stats else None
                        out_i = gtest_i.pvalue(D2r, kRi, kCi, rng, extra=ex_r)
                        self.trace_c_["t"].append(c + m_i - 1)
                        self.trace_c_["p"].append(out_i["p"])
                        rej = out_i["p"] <= a_i
                        m_al = max(m, m_i)
                if veto is not None and veto.get("act_L") is not None and not scr_on:
                    # Event-level screen (activation by timing).  The raw streak of the unchanged test
                    # runs as in DECK3; when r consecutive rejections have occurred and the event came
                    # within act_L samples of the restart (a reference that went stale early), the event
                    # is an alarm only if every one of its r windows has a flagged adjacent boundary.
                    # Otherwise the restart is silent: the reference is renewed after the current
                    # window as after an alarm, so the event sequence of DECK3 is kept and the timing
                    # of later events does not depend on the screen.
                    streak = streak + 1 if rej else 0
                    if streak >= r:
                        screen_upto(c + m)
                        lo_ = t + veto["n"] - 1
                        sharp = all(any(max(c - j_ * step_s - int(round(veto["back"] * m)), lo_) < e_ <=
                                        c - j_ * step_s + m - veto["m"] for e_ in veto["exc_a"]) for j_ in range(r))
                        L_ = c + m_al - 1 - t
                        short = L_ <= veto["act_L"] and veto["cnt"] >= veto["act_K"]
                        veto["cnt"] = veto["cnt"] + 1 if (not sharp and L_ <= veto["act_L"]) else 0
                        if short and not sharp:
                            # stale reference in the first act_L samples and no sharp boundary: from here
                            # to the next restart an alarm needs flagged boundaries (screened streak)
                            scr_on = True
                            streak = 0
                            self.silent_.append(c + m_al - 1)
                            c += step_s
                            continue
                        alarms.append(c + m_al - 1)
                        t = c + m_al
                        alarmed = True
                        break
                    c += step_s
                    continue
                if scr_on and veto.get("act_T") is not None and c + m_al - t > veto["act_L"] + veto["act_T"]:
                    # the screened stretch is over: renew the reference silently (the stretch costs at
                    # most act_T samples of delayed alarms on a stream whose events are sharp or rare)
                    self.silent_.append(c + m_al - 1)
                    t = c + m_al
                    alarmed = True
                    break
                if rej and veto is not None:
                    screen_upto(c + m)
                    lo_ = max(c - int(round(veto["back"] * m)), t + veto["n"] - 1)
                    rej = any(lo_ < e_ <= c + m - veto["m"] for e_ in veto["exc"])
                streak = streak + 1 if rej else 0
                if streak >= r:
                    alarms.append(c + m_al - 1)
                    t = c + m_al
                    alarmed = True
                    break
                c += step_s
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
