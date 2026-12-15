"""DECK (final design of the paper): three burn-in regimes, each with its own configuration.

Regime (decided once on the burn-in, so every guarantee below conditions on it):
  0  the gap rule gives g = 0 (no serial dependence detected)            -> base arguments
  1  g > 0 and every leading correlogram has a cut-off in the lag range  -> ``dep`` overrides
  2  g > 0 and some leading correlogram has no cut-off (unresolved range) -> ``ld`` overrides
     (without ``ld`` such a stream uses ``dep``, as in DECK v2)

Per-regime options on top of DECK v2 (keys of the base arguments, ``dep`` and ``ld``):
  stats  extra statistics in the max-standardized aggregate (``lin``: whitened mean difference,
         ``cov``: whitened second-moment difference, ``wg``: Gaussian kernels on whitened
         features).  Each is an unbiased U-statistic whose kernel is a fixed function of two samples
         (the whitening map is fixed on the burn-in), so it is computed from the same block-summed
         zero-diagonal matrices and shares the block permutation: the test stays exact.
  lag    None: fixed reference since the last restart (DECK v2).  An integer l >= 0: moving
         reference R = [c - L - n, c - L) with L = l*m for the current window C = [c, c + m); one
         rejection raises an alarm and the level solves the union bound
         n + L + m * sum_{k >= 0} (1 - k alpha)_+ >= A (core.scan_level), which needs no
         independence between tests.

  veto   (unresolved regime, final design) relevance screen.  A recorded-order stream whose correlogram
         has no cut-off is rarely stationary, so its test rejects at almost every step.  With
         ``veto = "ar"`` a rejection becomes an alarm when a screen also flags a change that is large
         for this stream: an autoregressive filter of every feature, fitted on the burn-in, gives
         residuals; adjacent windows of ``vn`` and ``vm`` residuals slide with step ``vstep * vm``; the
         effect size is the largest unbiased Gaussian MMD^2 over the bandwidths; a boundary is flagged
         when its effect size exceeds ``vk`` times the ``vq``-quantile of the effect sizes of all
         earlier boundaries of the stream (at least ``vk0``).  A rejection without a flagged boundary
         in its current window is discarded and monitoring goes on with the same reference.  Every
         alarm is a rejection of the unchanged test, so the run-length bound carries over and no
         property of the estimated filter enters it.

Options explored in the sixth design round on development data and not adopted (inert by default; see
experiments/r6_select.py and the supplement): ``filt`` (the test itself runs on the residuals; its level
failed on AR(1) streams with phi = 0.95, because the estimated filter leaves a faint long-memory trace),
``filt_gap = "raw"`` (the same with the guard gap of the stream; valid, no gain), ``relq`` (relevance
condition inside a moving-reference test) and ``confirm`` (a confirming test on moving windows).

With stats = "" and lag = None in every regime and no ``ld`` the alarms equal those of DECK v2.
CPU parts: the burn-in profile (small arrays) and bookkeeping; tests run on the GPU (CUDA required).
"""
from __future__ import annotations

import copy
import math
from typing import List, Optional

import numpy as np
import torch

from . import gpu
from .core import DECK, BlockPermMMDTest, dependence_profile, choose_blocks, scan_level

V3_KEYS = {"arl0", "alpha", "n0", "m0", "ref_cur_ratio", "run_rule", "grow", "stats", "lag", "rel",
           "filt", "filt_p", "filt_ic", "filt_cap", "filt_keep", "filt_gmin", "filt_gap", "step", "relq", "relk", "relk0", "relx", "confirm", "cn0", "cm0",
           "veto", "vp", "vn", "vm", "vstep", "vq", "vk", "vk0", "vback"}
VETO_KEYS = {"veto", "vp", "vn", "vm", "vstep", "vq", "vk", "vk0", "vback"}
FILT_KEYS = {"filt", "filt_p", "filt_ic", "filt_cap", "filt_keep", "filt_gmin", "filt_gap"}


def ar_sieve(Bs, pmax: int, ic: str = "aic", cap: Optional[float] = None):
    """Autoregressive sieve of every feature, fitted on the burn-in (GPU, float64).

    Yule-Walker coefficients by the Levinson-Durbin recursion, vectorized over the features; the
    order of each feature minimizes AIC (or BIC) over 0..pmax, as in the sieve bootstrap of
    Buhlmann (Bernoulli, 1997).  ``cap`` bounds the sum of the coefficients of a feature (the gain
    of the filter at frequency zero is 1 - sum), so that a share of a sustained level shift
    survives the filter.  Returns a (pmax, D) tensor phi with rows beyond the chosen order at zero:
    the residual of feature j is x_t - sum_k phi[k-1, j] x_{t-k}.
    """
    Z = gpu.to_dev(Bs - Bs.mean(0))
    N, D = Z.shape
    pmax = int(max(0, min(pmax, N // 4)))
    c = torch.stack([(Z[k:] * Z[:N - k]).sum(0) / N for k in range(pmax + 1)])
    c0 = torch.clamp(c[0], min=1e-12)
    rho = c / c0
    phi = torch.zeros((pmax, D), dtype=torch.float64, device=Z.device)
    best = torch.zeros_like(phi)
    v = torch.ones(D, dtype=torch.float64, device=Z.device)
    best_ic = torch.zeros(D, dtype=torch.float64, device=Z.device)        # order 0: N log 1 + 0
    pen = 2.0 if ic == "aic" else math.log(N)
    for q in range(1, pmax + 1):
        if q == 1:
            k = rho[1].clone()
        else:
            k = (rho[q] - (phi[:q - 1] * rho[1:q].flip(0)).sum(0)) / torch.clamp(v, min=1e-12)
        k = torch.clamp(k, -0.999, 0.999)
        new = phi.clone()
        if q > 1:
            new[:q - 1] = phi[:q - 1] - k[None, :] * phi[:q - 1].flip(0)
        new[q - 1] = k
        phi = new
        v = v * (1.0 - k ** 2)
        crit = N * torch.log(torch.clamp(v, min=1e-300)) + pen * q
        upd = crit < best_ic
        best[:, upd] = phi[:, upd]
        best_ic = torch.where(upd, crit, best_ic)
    if cap is not None:
        s = best.sum(0)
        best = best * torch.where(s > cap, cap / torch.clamp(s, min=1e-12), torch.ones_like(s))[None, :]
    return best


class _AggPerm(gpu.TorchBlockPerm):
    """TorchBlockPerm with the hard max over all kernels (Gaussian + extras) and an optional
    relevance threshold (round 3).

    rel = delta > 0: a window counts as a rejection under two conditions, p <= alpha and a kernel effect
    size of at least delta (a relevant change in the sense of Dette and Wied, JRSS-B 2016).  The effect
    size is the largest observed unbiased MMD^2 over the bounded Gaussian kernels of the aggregate (the
    bandwidths on standardized features and, with stats 'wg', those on whitened features), so it lies
    on one scale for every stream.  When it is below delta no permutation is drawn and p is reported
    as 1.  The filter can turn rejections into non-rejections and never the
    reverse, so each test keeps P(reject) <= alpha under exchangeability and the run-length bound of
    the level rule still holds.  rel = 0 reproduces the parent exactly (same random draws).
    """

    def __init__(self, test, rel: float = 0.0, rel_idx=(), adaptive: bool = False):
        super().__init__(test)
        self.rel = float(rel)
        self.rel_idx = list(rel_idx)
        # adaptive: the caller sets ``rel`` before every test (any real number or +inf) and the
        # effect size is always computed and returned as "s"
        self.adaptive = bool(adaptive)

    def pvalue(self, D2, kR: int, kC: int, rng: np.random.Generator, extra=None):
        if self.rel <= 0.0 and not self.adaptive:
            return super().pvalue(D2, kR, kC, rng, extra=extra)
        t = self.t
        k = kR + kC
        bk = t.b - t.gap
        n_eff, m_eff = float(kR * bk), float(kC * bk)
        Ms, r, tot = self.kernel_blocks(D2, k, extra)
        obs_idx = np.arange(kR, k)[None, :]
        s_obs = self._stats(Ms, r, tot, obs_idx, k, n_eff, m_eff)[:, 0]
        s_med = float(torch.max(s_obs[self.rel_idx]))
        if s_med < self.rel or (self.adaptive and s_med <= self.rel):
            return {"p": 1.0, "t": float("nan"), "draws": 0, "s": s_med}

        def draw(P):
            return np.argsort(rng.random((P, k)), axis=1)[:, :kC]

        s_pil = self._stats(Ms, r, tot, draw(t.n_pilot), k, n_eff, m_eff)
        mu = s_pil.mean(dim=1)
        sd = s_pil.std(dim=1, unbiased=True)
        sd = torch.where(sd > 1e-12, sd, torch.full_like(sd, 1e-12))
        t_obs = float(torch.max((s_obs - mu) / sd))
        thr = t_obs - 1e-9 * max(1.0, abs(t_obs))
        drawn, exceed = 0, 0
        while drawn < t.p_max:
            P = min(t.batch, t.p_max - drawn)
            s = self._stats(Ms, r, tot, draw(P), k, n_eff, m_eff)
            tt = torch.max((s - mu[:, None]) / sd[:, None], dim=0).values
            ex = (tt >= thr).cpu().numpy()
            cum = exceed + np.cumsum(ex)
            hit = np.nonzero(cum >= t.h)[0]
            if hit.size:
                L = drawn + int(hit[0]) + 1
                return {"p": t.h / L, "t": t_obs, "draws": L, "s": s_med}
            exceed = int(cum[-1])
            drawn += P
        return {"p": (exceed + 1.0) / (t.p_max + 1.0), "t": t_obs, "draws": drawn, "s": s_med}


class DECK3(DECK):
    name = "DECK3"

    def __init__(self, stats: str = "", lag: Optional[int] = None, ld: Optional[dict] = None,
                 dep: Optional[dict] = None, wd: int = 48, ridge: float = 0.1,
                 wg_mults=(0.5, 1.0, 2.0), unres_rule: str = "pc_or_pool", rel: float = 0.0, **kw):
        dep = dict(dep) if dep else None
        ld = dict(ld) if ld else None
        for nm, d in (("dep", dep), ("ld", ld)):
            if d and not set(d) <= V3_KEYS:
                raise ValueError(f"{nm} may set {sorted(V3_KEYS)} alone")
        # DECK's own constructor validates dep against its keys: pass the v2 part only
        dep_v2 = {k: v for k, v in dep.items() if k not in ("stats", "lag", "rel")} if dep else None
        self.rel = float(rel)
        super().__init__(dep=dep_v2, **kw)
        self.dep3 = dep
        self.ld = ld
        n0_ld = int(ld.get("n0", 0)) if ld else 0
        if "burnin" not in kw or kw.get("burnin") is None:
            self.burnin = max(self.burnin, n0_ld)
        if int(kw.get("grow", 0)) or any(int(d.get("grow", 0)) for d in (dep, ld) if d):
            raise ValueError("DECK3 has no growing reference (grow must be 0)")
        self.stats = str(stats or "")
        self.lag = lag
        self.wd, self.ridge = int(wd), float(ridge)
        self.wg_mults = tuple(wg_mults)
        self.unres_rule = unres_rule
        if gpu.device() is None:
            raise SystemExit("CUDA GPU required (gpu-compute rule)")

    # -- regime ------------------------------------------------------------------
    @staticmethod
    def unresolved(prof, N):
        m_max = int(math.ceil(math.sqrt(N))) + max(5, int(math.ceil(math.log10(N))))
        return max(prof.get("m_hat", 0), prof.get("m_pool", 0)) >= m_max

    # -- extra statistics ------------------------------------------------------------
    def _whitener(self, Bs):
        Bc = gpu.to_dev(Bs - Bs.mean(0))
        _, S, Vt = torch.linalg.svd(Bc, full_matrices=False)
        d = min(self.wd, Vt.shape[0])
        lam = S[:d] ** 2 / Bc.shape[0]
        lam_r = lam + self.ridge * lam.mean()
        cm = torch.as_tensor(Bs.mean(0), dtype=torch.float64, device=gpu.device())
        return Vt[:d].T / torch.sqrt(lam_r)[None, :], cm

    def _extras(self, stats, Rw, Cw):
        P = torch.cat([Rw, Cw], dim=0)
        d = P.shape[1]
        G = P @ P.T
        ex = []
        for s in stats:
            if s == "lin":
                ex.append(G / d)
            elif s == "cov":
                ex.append((G / d) ** 2)
            elif s == "wg":
                Dw = gpu.sq_dists_t(P)
                med = gpu.median_offdiag_t(Dw)
                ex += [torch.exp(-Dw / (c * med)) for c in self.wg_mults]
            else:
                raise ValueError(s)
        return ex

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
        if regime == 2 and cfg and cfg.get("veto"):
            pv = int(cfg.get("vp") or 1)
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
            vn, vm = int(cfg.get("vn") or 600), int(cfg.get("vm") or 300)
            veto = dict(n=vn, m=vm, step=max(1, int(round(float(cfg.get("vstep") or 0.5) * vm))),
                        q=float(cfg.get("vq") or 0.85), k=float(cfg.get("vk") or 1.5),
                        k0=int(cfg.get("vk0") or 8), back=float(cfg.get("vback") or 1.0),
                        c=pv + vn, hist=[], exc=[],
                        tb=gpu.TorchBlockPerm(BlockPermMMDTest(b=1, bw_mults=self.bw_mults, gap=0)))
            self.pfilt_ = pv

            def screen_upto(t_avail):
                v = veto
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
        self.trace_ = {"t": [], "p": [], "stat": [], "s": []}
        alarms: List[int] = []
        t = nb + (max(gap, g_r) if conf else gap)
        while t + n_sched + L + m <= T:
            c = t + n_sched + L
            alarmed = False
            streak = 0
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
                if rej and veto is not None:
                    # flagged boundaries inside the last (1 + vback) current windows, with a reference
                    # window that starts after the last restart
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
