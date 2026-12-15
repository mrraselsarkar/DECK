"""DECK: DEpendence-Calibrated Kernel drift detection (proposed method).

Online procedure (one stream):

1. Burn-in.  The first max(n0, MIN_BURNIN = 1200) samples fix the feature
   scaling (per-feature mean/std) and an optional linear encoder.  With
   ``block='auto'`` the dependence profile of the leading principal-component
   scores (correlogram cut-off q_hat, pooled cut-off, integrated
   autocorrelation time theta_hat) gives the gap g = max(q_hat,
   round(c_g (theta_hat - 1))) and the block length b = max(1, g) + g; each
   block keeps its first u = b - g samples.  The burn-in is never used by a
   test, and the first used sample lies g samples after it.
2. Regime.  The verdict of the burn-in (g = 0 or g > 0) selects the
   configuration: the arguments of the constructor for g = 0 and the keys of
   ``dep`` for g > 0.  With ``run_rule = 0`` (dependence switch) an alarm needs
   r = 2 consecutive rejections when g = 0 and r = 1 otherwise.
3. Window geometry.  n0 and m0 count used samples:
   k_C = max(ceil(m0/u), min_cur_blocks) current blocks (m = k_C b samples)
   and k_R = max(ceil(n0/u), ref_cur_ratio k_C) reference blocks (n = k_R b).
4. Level.  With a target in-control average run length ``arl0`` the per-test
   level solves sum_{k=1..r} alpha^-k = (arl0 - n)/m (alpha = m/(arl0 - n) for
   r = 1), capped at 0.5; then ARL0 >= n + m sum_k alpha^-k >= arl0.
5. Monitoring.  A reference R of n fresh samples is collected; the stream is
   then cut into consecutive DISJOINT current windows C of m samples.  Each
   (R, C) pair is tested with a block-permutation test of the pooled used
   samples.  The statistic aggregates unbiased MMD^2 over several Gaussian
   bandwidths (multiples of the pooled median heuristic), each standardised by
   the mean and s.d. of an independent pilot set of permutations.
6. Alarm and reset.  After r consecutive tests with p <= alpha an alarm is
   raised at the last index of C; the detector discards R and collects a fresh
   reference from the samples that follow the alarm.

The p-value is the Besag-Clifford sequential Monte-Carlo p-value: permutations
are drawn until ``h`` exceed the observed statistic or ``p_max`` have been
drawn; p = h / L if stopped early after L draws, otherwise (G+1)/(p_max+1).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .base import Detector, sq_dists, median_sq_dist
from . import gpu


# ---------------------------------------------------------------------------
# Politis-White automatic block length
# ---------------------------------------------------------------------------
def pw_block_length(x: np.ndarray) -> Dict[str, float]:
    """Politis & White (2004) optimal block length, with the correction of
    Patton, Politis & White (2009).  Returns the stationary-bootstrap (SB)
    and circular-block-bootstrap (CB) block lengths for a univariate series."""
    x = np.asarray(x, dtype=np.float64).ravel()
    N = x.size
    if N < 16:
        return {"sb": 1.0, "cb": 1.0}
    e = x - x.mean()
    kn = max(5, int(math.ceil(math.log10(N))))
    m_max = int(math.ceil(math.sqrt(N))) + kn
    b_max = math.ceil(min(3.0 * math.sqrt(N), N / 3.0))
    R = np.array([e[k:] @ e[:N - k] / N for k in range(m_max + kn + 1)])
    if R[0] <= 0:
        return {"sb": 1.0, "cb": 1.0}
    rho = np.abs(R / R[0])
    cv = 2.0 * math.sqrt(math.log10(N) / N)
    m_hat = None
    for k in range(0, m_max + 1):
        if np.all(rho[k + 1:k + 1 + kn] < cv):
            m_hat = k
            break
    M = 2 * max(m_hat, 1) if m_hat is not None else m_max
    M = min(M, m_max)

    def lam(s):
        s = abs(s)
        if s <= 0.5:
            return 1.0
        if s <= 1.0:
            return 2.0 * (1.0 - s)
        return 0.0

    G = 0.0
    g0 = R[0]
    for k in range(1, M + 1):
        w = lam(k / M)
        G += 2.0 * w * k * R[k]
        g0 += 2.0 * w * R[k]
    if g0 <= 0 or G == 0:
        return {"sb": 1.0, "cb": 1.0}
    D_sb = 2.0 * g0 ** 2
    D_cb = (4.0 / 3.0) * g0 ** 2
    b_sb = (2.0 * G ** 2 / D_sb) ** (1.0 / 3.0) * N ** (1.0 / 3.0)
    b_cb = (2.0 * G ** 2 / D_cb) ** (1.0 / 3.0) * N ** (1.0 / 3.0)
    return {"sb": float(min(max(b_sb, 1.0), b_max)),
            "cb": float(min(max(b_cb, 1.0), b_max))}


def flat_top_iat(x: np.ndarray) -> Dict[str, float]:
    """Flat-top lag-window estimate (Politis & White 2004, step 1-2) of the
    integrated autocorrelation time tau = 1 + 2 sum_k rho(k) of a univariate
    series, plus the correlogram cut-off m_hat (estimated dependence range)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    N = x.size
    if N < 16:
        return {"tau": 1.0, "m_hat": 0.0}
    e = x - x.mean()
    kn = max(5, int(math.ceil(math.log10(N))))
    m_max = int(math.ceil(math.sqrt(N))) + kn
    R = np.array([e[k:] @ e[:N - k] / N for k in range(m_max + kn + 1)])
    if R[0] <= 0:
        return {"tau": 1.0, "m_hat": 0.0}
    rho = R / R[0]
    cv = 2.0 * math.sqrt(math.log10(N) / N)
    m_hat = None
    for k in range(0, m_max + 1):
        if np.all(np.abs(rho[k + 1:k + 1 + kn]) < cv):
            m_hat = k
            break
    M = 2 * max(m_hat, 1) if m_hat is not None else m_max
    M = min(M, m_max)
    tau = 1.0
    for k in range(1, M + 1):
        s = k / M
        w = 1.0 if s <= 0.5 else 2.0 * (1.0 - s)
        tau += 2.0 * w * rho[k]
    return {"tau": float(max(tau, 1.0)), "m_hat": float(m_hat if m_hat is not None else m_max)}


def pooled_cutoff(Zc: np.ndarray) -> Dict[str, float]:
    """Correlogram cut-off of the trace autocorrelation pooled over all features.

    rho(l) = sum_t <z_t, z_{t+l}> / sum_t |z_t|^2 on the centred sample.  For a
    serially independent sample its null standard deviation is 1/sqrt(N D_eff),
    with the effective dimension D_eff = tr(S)^2 / tr(S^2) of the sample covariance
    S, so the cut-off rule of Politis (2003) is applied with N D_eff in place of N.
    Weak dependence spread over many features adds up in a kernel two-sample
    statistic; the pooled correlogram detects it although each feature alone
    stays below its own threshold."""
    N, D = Zc.shape
    if N < 16:
        return {"m_pool": 0.0, "d_eff": 1.0, "rho1_pool": 0.0}
    dev = gpu.device()
    Zt = gpu.to_dev(Zc) if dev is not None else None
    if Zt is not None:
        G = (Zt.T @ Zt if D <= N else Zt @ Zt.T) / N
        tr1, tr2 = float(G.diagonal().sum()), float((G * G).sum())
        del G
    elif D <= N:
        S = Zc.T @ Zc / N
        tr1, tr2 = float(np.trace(S)), float((S * S).sum())
    else:
        G = Zc @ Zc.T / N
        tr1, tr2 = float(np.trace(G)), float((G * G).sum())
    if tr1 <= 0 or tr2 <= 0:
        return {"m_pool": 0.0, "d_eff": 1.0, "rho1_pool": 0.0}
    d_eff = tr1 * tr1 / tr2
    kn = max(5, int(math.ceil(math.log10(N))))
    m_max = int(math.ceil(math.sqrt(N))) + kn
    if Zt is not None:
        g0 = float((Zt * Zt).sum())
        rho = np.array([float((Zt[l:] * Zt[:N - l]).sum()) / g0 for l in range(m_max + kn + 1)])
    else:
        g0 = float((Zc * Zc).sum())
        rho = np.array([float((Zc[l:] * Zc[:N - l]).sum()) / g0 for l in range(m_max + kn + 1)])
    ne = N * d_eff
    cv = 2.0 * math.sqrt(math.log10(ne) / ne)
    m_hat = m_max
    for k in range(0, m_max + 1):
        if np.all(np.abs(rho[k + 1:k + 1 + kn]) < cv):
            m_hat = k
            break
    return {"m_pool": float(m_hat), "d_eff": float(d_eff), "rho1_pool": float(rho[1])}


def dependence_profile(Z: np.ndarray, n_pc: int = 3, pooled: bool = False) -> Dict[str, float]:
    """Dependence summary of a multivariate burn-in sample: the maximum over
    the leading principal-component score series of the flat-top integrated
    autocorrelation time, of the correlogram cut-off and of the Politis-White
    block lengths.  With ``pooled`` the correlogram cut-off of the trace
    autocorrelation over all features (``pooled_cutoff``) is added."""
    Z = np.asarray(Z, dtype=np.float64)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    r = int(min(n_pc, Zc.shape[1]))
    if Zc.shape[1] > r:
        if gpu.device() is not None:
            U, S, _ = torch.linalg.svd(gpu.to_dev(Zc), full_matrices=False)
            scores = (U[:, :r] * S[:r]).cpu().numpy()
        else:
            U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
            scores = U[:, :r] * S[:r]
    else:
        scores = Zc
    taus, mh, cbs = [], [], []
    for j in range(scores.shape[1]):
        f = flat_top_iat(scores[:, j])
        taus.append(f["tau"]); mh.append(f["m_hat"])
        cbs.append(pw_block_length(scores[:, j])["cb"])
    out = {"tau": float(max(taus)), "m_hat": float(max(mh)), "pw_cb": float(max(cbs))}
    if pooled:
        out.update(pooled_cutoff(Zc))
    return out


def choose_blocks(prof: Dict[str, float], rule: str = "gap", c_gap: float = 1.5,
                  r_used: float = 1.0, b_max: int = 400):
    """Map a dependence profile to (block length b, guard gap g).

    rule='gap' (default): g = max(m_hat, round(c_gap (tau - 1))), where m_hat
        is the Politis-White correlogram cut-off (an estimate of the dependence
        range q of a q-dependent stream); if this gives g = 0 and the profile holds
        the pooled cut-off m_pool, g = m_pool; used part u = max(1, ceil(r_used g)),
        b = u + g.  With tau ~ 1 and m_hat = 0 this gives b = 1, g = 0, i.e.
        the ordinary exact permutation test.
    rule='pw': Politis-White circular-block length, no gap (ablation).
    """
    if rule == "pw":
        return int(min(max(1, math.ceil(prof["pw_cb"])), b_max)), 0
    g = int(math.floor(max(0.0, c_gap * (prof["tau"] - 1.0)) + 0.5))   # nearest integer
    g = max(g, int(prof.get("m_hat", 0)))
    if g == 0:
        # no dependence on the leading components: the pooled correlogram over all
        # features (when computed) decides whether weak dependence is present
        g = int(prof.get("m_pool", 0))
    u = max(1, int(math.ceil(r_used * g)))
    b = u + g
    if b > b_max:
        g = int(round(b_max * g / b)); b = b_max
    return int(b), int(g)


def auto_block_length(Z: np.ndarray, n_pc: int = 3, kind: str = "cb") -> float:
    """Data-driven block length for a multivariate burn-in sample Z (N x d):
    the largest Politis-White length over the leading ``n_pc`` principal
    component score series (conservative choice)."""
    Z = np.asarray(Z, dtype=np.float64)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    r = int(min(n_pc, Zc.shape[1]))
    if Zc.shape[1] > r:
        # leading PCs via SVD of the (small) burn-in sample
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        scores = U[:, :r] * S[:r]
    else:
        scores = Zc
    vals = [pw_block_length(scores[:, j])[kind] for j in range(scores.shape[1])]
    return float(max(vals)) if vals else 1.0


# ---------------------------------------------------------------------------
# Block-permutation multi-kernel MMD test
# ---------------------------------------------------------------------------
class BlockPermMMDTest:
    """Exact (under block exchangeability) permutation test of R vs C.

    Parameters
    ----------
    b : block length (samples per block); R and C must be whole blocks.
    bw_mults : bandwidth multipliers c_l; kernel l is exp(-||z-z'||^2/(c_l * med))
        with med the median pairwise squared distance of the pooled sample.
    n_pilot : permutations used ONLY to standardise the per-kernel statistics.
    h, p_max, batch : Besag-Clifford sequential p-value settings.
    gap : samples dropped at the end of each block (gapped variant of Thm 2).
    """

    def __init__(self, b: int = 1, bw_mults: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
                 n_pilot: int = 100, h: int = 10, p_max: int = 1999,
                 batch: int = 200, gap: int = 0):
        self.b = int(b)
        self.bw_mults = tuple(float(c) for c in bw_mults)
        self.n_pilot = int(n_pilot)
        self.h = int(h)
        self.p_max = int(p_max)
        self.batch = int(batch)
        self.gap = int(gap)
        if self.gap >= self.b:
            raise ValueError("gap must be smaller than the block length")

    # -- statistics for many cur-block selections at once -----------------
    @staticmethod
    def _mmd_for_selections(Ms, r, tot, idx, n_eff, m_eff):
        """Ms: (L,k,k) block-summed zero-diagonal kernels; r: (L,k) row sums;
        tot: (L,); idx: (P,kC) indices of blocks assigned to the current
        window.  Returns unbiased MMD^2, shape (L,P)."""
        sub = Ms[:, idx[:, :, None], idx[:, None, :]]          # (L,P,kC,kC)
        S_cc = sub.sum(axis=(2, 3))
        sr = r[:, idx].sum(axis=2)                              # (L,P)
        S_cr = sr - S_cc
        S_rr = tot[:, None] - 2.0 * sr + S_cc
        return (S_rr / (n_eff * (n_eff - 1.0))
                + S_cc / (m_eff * (m_eff - 1.0))
                - 2.0 * S_cr / (n_eff * m_eff))

    def kernel_blocks(self, D2: np.ndarray, k: int, extra=None):
        """Block-summed kernel matrices for a pooled squared-distance matrix
        D2 whose rows are already restricted to the kept samples.  ``extra``:
        further full kernel matrices on the same pooled samples (e.g. the
        quadratic kernel), each a symmetric function of the pooled sample."""
        bk = self.b - self.gap
        med = median_sq_dist(D2)
        Ms = []
        kers = [np.exp(-D2 / (c * med)) for c in self.bw_mults] + list(extra or [])
        for K in kers:
            np.fill_diagonal(K, 0.0)
            if bk == 1:
                Ms.append(K)
            else:
                Ms.append(K.reshape(k, bk, k, bk).sum(axis=(1, 3)))
        Ms = np.stack(Ms)
        r = Ms.sum(axis=2)
        tot = r.sum(axis=1)
        return Ms, r, tot

    def pvalue(self, D2: np.ndarray, kR: int, kC: int,
               rng: np.random.Generator, extra=None) -> Dict[str, float]:
        """D2: squared distances of the kept pooled samples, reference blocks
        first.  Returns dict with p-value, observed statistic, draws used."""
        k = kR + kC
        bk = self.b - self.gap
        n_eff, m_eff = float(kR * bk), float(kC * bk)
        Ms, r, tot = self.kernel_blocks(D2, k, extra)

        def draw(P):
            return np.argsort(rng.random((P, k)), axis=1)[:, :kC]

        obs_idx = np.arange(kR, k)[None, :]
        s_obs = self._mmd_for_selections(Ms, r, tot, obs_idx, n_eff, m_eff)[:, 0]
        # pilot permutations -> standardisation constants (independent of obs)
        s_pil = self._mmd_for_selections(Ms, r, tot, draw(self.n_pilot), n_eff, m_eff)
        mu = s_pil.mean(axis=1)
        sd = s_pil.std(axis=1, ddof=1)
        sd = np.where(sd > 1e-12, sd, 1e-12)
        t_obs = float(np.max((s_obs - mu) / sd))

        # Besag-Clifford sequential Monte-Carlo p-value
        drawn, exceed = 0, 0
        while drawn < self.p_max:
            P = min(self.batch, self.p_max - drawn)
            s = self._mmd_for_selections(Ms, r, tot, draw(P), n_eff, m_eff)
            t = np.max((s - mu[:, None]) / sd[:, None], axis=0)
            ex = t >= t_obs
            cum = exceed + np.cumsum(ex)
            hit = np.nonzero(cum >= self.h)[0]
            if hit.size:
                L = drawn + int(hit[0]) + 1
                return {"p": self.h / L, "t": t_obs, "draws": L}
            exceed = int(cum[-1])
            drawn += P
        return {"p": (exceed + 1.0) / (self.p_max + 1.0), "t": t_obs, "draws": drawn}


# ---------------------------------------------------------------------------
# The DECK detector
# ---------------------------------------------------------------------------
MIN_BURNIN = 1200
DEP_KEYS = {"arl0", "alpha", "n0", "m0", "ref_cur_ratio", "run_rule", "grow"}


class DECK(Detector):
    """Dependence-calibrated kernel drift detector (proposed).

    Parameters
    ----------
    n0, m0 : nominal reference / current window sizes (samples) for b = 1.
    arl0 : target in-control average run length (samples); sets alpha.
    alpha : per-test level; overrides ``arl0`` when given.
    block : 'auto' (Politis-White on the burn-in) or a fixed integer b.
    b_max : cap on the block length.
    bw_mults : Gaussian bandwidth multipliers of the pooled median heuristic.
    encoder : None (standardised features), 'rp:d' (Gaussian random
        projection to d dims), 'pca:d' (PCA fitted on the burn-in).  Learned
        encoders (e.g. Chronos-Bolt) are applied upstream: pass embeddings
        as X.
    """
    name = "DECK"
    supervised = False
    uses_gpu = True

    def __init__(self, n0: int = 300, m0: int = 60, arl0: float = 20000.0,
                 alpha: Optional[float] = None, block: Union[str, int] = "auto",
                 b_max: int = 400, min_cur_blocks: int = 3, ref_cur_ratio: int = 5,
                 bw_mults: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
                 n_pilot: int = 100, h: int = 10, p_max: Optional[int] = None,
                 gap: int = 0, encoder: Optional[str] = None, burnin: Optional[int] = None,
                 c_gap: float = 1.5, r_used: float = 1.0, geom_on_used: bool = True,
                 quad: bool = False, grow: int = 0, prewhiten: bool = False,
                 run_rule: int = 0, pooled: bool = True, dep: Optional[dict] = None,
                 name: Optional[str] = None):
        self.n0, self.m0 = int(n0), int(m0)
        self.arl0 = float(arl0)
        self.alpha = alpha
        self.block = block
        self.b_max = int(b_max)
        self.min_cur_blocks = int(min_cur_blocks)
        self.ref_cur_ratio = int(ref_cur_ratio)
        self.bw_mults = tuple(bw_mults)
        self.n_pilot = int(n_pilot)
        self.h = int(h)
        self.p_max = p_max
        self.gap = int(gap)
        self.encoder = encoder
        # dep: the configuration used when the burn-in finds serial dependence (the gap rule
        # gives g > 0); its keys override the arguments above for such a stream.
        self.dep = dict(dep) if dep else None
        if self.dep and not set(self.dep) <= DEP_KEYS:
            raise ValueError(f"dep may set {sorted(DEP_KEYS)} alone")
        n0_dep = int(self.dep.get("n0", 0)) if self.dep else 0
        # the dependence profile needs at least MIN_BURNIN samples, whatever the window
        self.burnin = int(burnin) if burnin is not None else max(int(n0), n0_dep, MIN_BURNIN)
        self.c_gap = float(c_gap)
        self.r_used = float(r_used)
        self.geom_on_used = bool(geom_on_used)
        self.quad = bool(quad)
        self.grow = int(grow)
        self.prewhiten = bool(prewhiten)
        self.run_rule = int(run_rule)
        self.pooled = bool(pooled)
        if name is not None:
            self.name = name
        self.trace_: Dict[str, list] = {}

    # -- geometry -----------------------------------------------------------
    def geometry(self, b: int, gap: int = 0):
        """Blocks per window.  With geom_on_used (default) n0 and m0 count the
        used samples, so every test sees at least n0 and m0 samples and the
        windows lengthen by b/u under dependence; otherwise they count all samples."""
        u = b - gap if self.geom_on_used else b
        kC = max(int(math.ceil(self.m0 / u)), self.min_cur_blocks)
        kR = max(int(math.ceil(self.n0 / u)), self.ref_cur_ratio * kC)
        return kR, kC, kR * b, kC * b

    def level(self, n: int, m: int, J: int = 0) -> float:
        """Per-test level for the target arl0.  J = 0: alpha = m/(arl0 - n).
        J > 0 growth tests: the largest alpha with
        (1 - J alpha) (n + m (1 - J alpha)/alpha) >= arl0 (growing-reference bound)."""
        if self.alpha is not None:
            return float(self.alpha)
        if self.arl0 <= n + m:
            return 0.5
        r = getattr(self, "r_", None) or max(1, getattr(self, "run_rule", 1))
        if J <= 0 and r > 1:
            # r consecutive rejections: E[tests | R] = sum_{k=1}^r pi^-k, convex in pi
            target = (self.arl0 - n) / m
            lo, hi = 1e-9, 0.999
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if sum(mid ** -k for k in range(1, r + 1)) >= target:
                    lo = mid
                else:
                    hi = mid
            return float(lo)
        if J <= 0:
            return float(min(0.5, m / (self.arl0 - n)))
        if r > 1:
            raise ValueError("a growing reference needs the single rule (run_rule = 1)")

        def bound(a):
            return (1.0 - J * a) * (n + m * (1.0 - J * a) / a)

        lo, hi = 1e-9, min(0.5, 1.0 / J - 1e-9)
        if bound(hi) >= self.arl0:
            return float(hi)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if bound(mid) >= self.arl0:
                lo = mid
            else:
                hi = mid
        return float(lo)

    # -- main loop ----------------------------------------------------------
    def run(self, X: np.ndarray, y: Optional[np.ndarray] = None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0
        W = None
        if isinstance(self.encoder, str) and self.encoder.startswith("rp:"):
            d = int(self.encoder.split(":")[1])
            W = np.random.default_rng(10_000 + seed).standard_normal((D, d)) / math.sqrt(d)
        elif isinstance(self.encoder, str) and self.encoder.startswith("pca:"):
            d = int(self.encoder.split(":")[1])
            Bs = (B - mu) / sd
            if gpu.device() is not None:
                _, _, Vt = torch.linalg.svd(gpu.to_dev(Bs - Bs.mean(0)), full_matrices=False)
                Vt = Vt.cpu().numpy()
            else:
                _, _, Vt = np.linalg.svd(Bs - Bs.mean(0), full_matrices=False)
            W = Vt[:min(d, Vt.shape[0])].T

        def enc0(A):
            A = (A - mu) / sd
            return A @ W if W is not None else A

        phi = None
        if self.prewhiten:
            # per-feature AR(1) prewhitening fixed on the burn-in: r_t = z_t - phi * z_{t-1}
            Zb = enc0(B)
            Zc = Zb - Zb.mean(axis=0)
            den = (Zc[:-1] ** 2).sum(axis=0)
            phi = np.clip((Zc[1:] * Zc[:-1]).sum(axis=0) / np.where(den > 1e-12, den, 1.0), -0.99, 0.99)
        self.phi_ = phi

        def encw(a, e):
            if phi is None:
                return enc0(X[a:e])
            Z = enc0(X[max(a - 1, 0):e])
            if a == 0:
                Z = np.vstack([Z[:1], Z])
            return Z[1:] - phi * Z[:-1]

        def enc(A):  # used for the burn-in profile only
            if phi is None:
                return enc0(A)
            Z = enc0(A)
            return Z[1:] - phi * Z[:-1]

        gap = self.gap
        prof = None
        if self.block in ("auto", "pw") or self.run_rule == 0 or self.dep:
            prof = dependence_profile(enc(B), pooled=self.pooled)
            self.profile_ = prof
        # branch: 0 when the burn-in shows no serial dependence, 1 otherwise; with ``dep`` the
        # branch selects the configuration (C is self or a copy carrying the dep settings)
        b_gap, _ = (choose_blocks(prof, rule="gap", c_gap=self.c_gap, r_used=self.r_used,
                                  b_max=self.b_max) if prof is not None else (1, 0))
        self.branch_ = 0 if b_gap == 1 else 1
        C = self
        if self.dep and self.branch_ == 1:
            C = copy.copy(self)
            for k, v in self.dep.items():
                setattr(C, k, v)
        if self.block in ("auto", "pw"):
            b, gap = choose_blocks(prof, rule="gap" if self.block == "auto" else "pw",
                                   c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
            b_hat = prof["tau"]
        else:
            b_hat = float(self.block)
            b = int(self.block)
        kR, kC, n, m = C.geometry(b, gap)
        # stopping rule: r consecutive rejections.  run_rule = 0 is the dependence
        # switch: two in a row when the burn-in profile finds no serial dependence
        # (gap rule gives b = 1, g = 0), one otherwise.  The switch reads the profile
        # whatever the block setting, so the block ablations keep it.
        if C.run_rule == 0:
            self.r_ = 2 if b_gap == 1 else 1
        else:
            self.r_ = int(C.run_rule)
        C.r_ = self.r_
        J = max(0, min(int(C.grow), (kR - kC) // kC))   # growth tests after each (re)start
        n1 = n - J * m                                   # initial reference length
        alpha = C.level(n, m, J)
        self.J_, self.n1_ = J, n1
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = BlockPermMMDTest(b=b, bw_mults=self.bw_mults, n_pilot=self.n_pilot,
                                h=self.h, p_max=p_max, gap=gap)
        keep_in_block = np.arange(b) < (b - gap)
        self.gap_ = gap
        dev = gpu.device()
        gtest = gpu.TorchBlockPerm(test) if dev is not None else None
        self.device_ = gpu.run_info()["device"]

        self.b_hat_, self.b_, self.n_, self.m_, self.alpha_ = b_hat, b, n, m, alpha
        self.trace_ = {"t": [], "p": [], "stat": []}
        alarms: List[int] = []
        t = nb + gap          # the burn-in ends g samples before the first used sample
        while t + n1 + m <= T:
            re = t + n1          # end of the reference; it grows by m per test until n
            R = DRR = None
            c = re
            alarmed = False
            streak = 0
            while c + m <= T:
                if R is None or R.shape[0] != ((re - t) // b) * (b - gap):
                    kRj = (re - t) // b
                    R = encw(t, re)[np.tile(keep_in_block, kRj)]
                    if gtest is not None:
                        Rt = gpu.to_dev(R)
                        DRR = gpu.sq_dists_t(Rt)
                    else:
                        DRR = sq_dists(R)
                C = encw(c, c + m)[np.tile(keep_in_block, kC)]
                extra = None
                if gtest is not None:
                    # pooled distance matrix on the GPU, reusing the cached R-R part
                    Ct = gpu.to_dev(C)
                    RC = gpu.cross_sq_dists_t(Rt, Ct)
                    D2 = torch.cat([torch.cat([DRR, RC], dim=1),
                                    torch.cat([RC.T, gpu.sq_dists_t(Ct)], dim=1)], dim=0)
                    if self.quad:
                        P = torch.cat([Rt, Ct], dim=0)
                        P = P - P.mean(dim=0, keepdim=True)
                        extra = [(1.0 + (P @ P.T) / P.shape[1]) ** 2]
                    out = gtest.pvalue(D2, kRj, kC, rng, extra=extra)
                else:
                    # assemble pooled distance matrix reusing the cached R-R part
                    RC = (np.einsum("ij,ij->i", R, R)[:, None]
                          + np.einsum("ij,ij->i", C, C)[None, :] - 2.0 * R @ C.T)
                    np.maximum(RC, 0.0, out=RC)
                    CC = sq_dists(C)
                    D2 = np.block([[DRR, RC], [RC.T, CC]])
                    if self.quad:
                        # quadratic kernel (1 + <u,v>/d)^2 on features centred at the
                        # pooled mean: a symmetric function of the pooled sample
                        P = np.vstack([R, C])
                        P = P - P.mean(axis=0, keepdims=True)
                        extra = [(1.0 + (P @ P.T) / P.shape[1]) ** 2]
                    out = test.pvalue(D2, kRj, kC, rng, extra=extra)
                self.trace_["t"].append(c + m - 1)
                self.trace_["p"].append(out["p"])
                self.trace_["stat"].append(out["t"])
                streak = streak + 1 if out["p"] <= alpha else 0
                if streak >= self.r_:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += m
                if re < t + n:
                    re = c       # growth: the tested window joins the reference
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)


def make_raw_mmd(**kw) -> DECK:
    """Raw-MMD baseline: the same windows, reset rule and level as DECK but a
    single median-heuristic kernel and i.i.d. (point) permutation."""
    kw.setdefault("block", 1)
    kw.setdefault("bw_mults", (1.0,))
    kw.setdefault("run_rule", 1)                 # one rejection raises an alarm
    kw.setdefault("pooled", False)
    kw.setdefault("burnin", int(kw.get("n0", 300)))
    return DECK(name="Raw-MMD", **kw)


# ---------------------------------------------------------------------------
# DECK-scan: multi-scale scan over the windows since the reference
# ---------------------------------------------------------------------------
def scan_level(arl0: float, n: int, m: int) -> float:
    """Largest per-step level alpha with n + m * S(alpha) >= arl0, where
    S(alpha) = sum_{k=0}^{J} (1 - k alpha), J = floor(1/alpha), is the union-bound
    lower bound on the expected number of steps until the first rejection."""
    if arl0 <= n + m:
        return 0.5

    def bound(a):
        J = math.floor(1.0 / a)
        return n + m * ((J + 1) - a * J * (J + 1) / 2.0)

    lo, hi = 1e-9, 0.5
    if bound(hi) >= arl0:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bound(mid) >= arl0:
            lo = mid
        else:
            hi = mid
    return float(lo)


class ScanPermTest:
    """Block-permutation test of a reference R against the union of the last
    s current windows, jointly for every scale s in ``scales``.  The pooled
    blocks are the kR reference blocks followed by Kj windows of kC blocks each
    (oldest first).  The statistic is the maximum over scales and bandwidths of
    the unbiased MMD^2 standardised by pilot permutations; one permutation of
    the pooled blocks serves every scale, so the test is exact under block
    exchangeability."""

    def __init__(self, b: int, gap: int, bw_mults, n_pilot: int = 100, h: int = 10,
                 p_max: int = 1999, batch: int = 200, agg: str = "max"):
        self.agg = agg
        self.b, self.gap = int(b), int(gap)
        self.bw_mults = tuple(float(c) for c in bw_mults)
        self.n_pilot, self.h, self.p_max, self.batch = int(n_pilot), int(h), int(p_max), int(batch)

    def _blocks(self, D2, k):
        bk = self.b - self.gap
        med = median_sq_dist(D2)
        Ms = []
        for c in self.bw_mults:
            K = np.exp(-D2 / (c * med))
            np.fill_diagonal(K, 0.0)
            Ms.append(K if bk == 1 else K.reshape(k, bk, k, bk).sum(axis=(1, 3)))
        Ms = np.stack(Ms)
        r = Ms.sum(axis=2)
        return Ms, r, r.sum(axis=1)

    @staticmethod
    def _stats(Ms, r, tot, cur, kR, kC, Kj, scales, u):
        """cur: (P, Kj*kC) blocks placed in the current positions (window order).
        Returns (L, S, P) unbiased MMD^2 for each bandwidth and scale."""
        L = Ms.shape[0]
        P = cur.shape[0]
        sub = Ms[:, cur[:, :, None], cur[:, None, :]]                  # (L,P,Kc,Kc)
        W = sub.reshape(L, P, Kj, kC, Kj, kC).sum(axis=(3, 5))          # window-level sums
        rw = r[:, cur].reshape(L, P, Kj, kC).sum(axis=3)                # row sums per window
        n = kR * u
        S_rr = tot[:, None] - 2.0 * rw.sum(axis=2) + W.sum(axis=(2, 3))
        out = np.empty((L, len(scales), P))
        for i, s in enumerate(scales):
            a = Kj - s
            S_cc = W[:, :, a:, a:].sum(axis=(2, 3))
            S_cr = rw[:, :, a:].sum(axis=2) - W[:, :, a:, :].sum(axis=(2, 3))
            ms = s * kC * u
            out[:, i, :] = S_rr / (n * (n - 1.0)) + S_cc / (ms * (ms - 1.0)) - 2.0 * S_cr / (n * ms)
        return out

    def pvalue(self, D2, kR, kC, Kj, scales, rng):
        k = kR + Kj * kC
        u = self.b - self.gap
        Ms, r, tot = self._blocks(D2, k)

        def draw(P):
            return np.argsort(rng.random((P, k)), axis=1)[:, kR:]

        obs = np.arange(kR, k)[None, :]
        s_obs = self._stats(Ms, r, tot, obs, kR, kC, Kj, scales, u)[:, :, 0]
        s_pil = self._stats(Ms, r, tot, draw(self.n_pilot), kR, kC, Kj, scales, u)
        mu = s_pil.mean(axis=2)
        sd = s_pil.std(axis=2, ddof=1)
        sd = np.where(sd > 1e-12, sd, 1e-12)
        def combine(z):           # z: (L*S, P) standardised statistics
            if self.agg == "fuse":   # soft maximum (log-sum-exp), as in MMD-FUSE
                zm = z.max(axis=0)
                return zm + np.log(np.exp(z - zm).sum(axis=0))
            return z.max(axis=0)

        t_obs = float(combine(((s_obs - mu) / sd).reshape(-1, 1))[0])
        drawn, exceed = 0, 0
        while drawn < self.p_max:
            P = min(self.batch, self.p_max - drawn)
            s = self._stats(Ms, r, tot, draw(P), kR, kC, Kj, scales, u)
            t = combine(((s - mu[:, :, None]) / sd[:, :, None]).reshape(-1, P))
            cum = exceed + np.cumsum(t >= t_obs)
            hit = np.nonzero(cum >= self.h)[0]
            if hit.size:
                L = drawn + int(hit[0]) + 1
                return {"p": self.h / L, "t": t_obs, "draws": L}
            exceed = int(cum[-1])
            drawn += P
        return {"p": (exceed + 1.0) / (self.p_max + 1.0), "t": t_obs, "draws": drawn}


class DECKScan(DECK):
    """DECK with a multi-scale scan.  After the reference R (n samples), one
    current window of m samples arrives per step; at step j the test compares R
    with the union of the last s windows for every dyadic scale s <= min(j, K).
    A union bound over steps sets the per-step level (scan_level), so that
    ARL0 >= arl0.  With g = 0 the samples are grouped into pseudo-blocks of
    b = ceil(m0 / kc_target) samples (exact for exchangeable samples)."""
    name = "DECK"

    def __init__(self, K: int = 8, kc_target: int = 24, agg: str = "max", **kw):
        super().__init__(**kw)
        self.agg = agg
        self.K = int(K)
        self.kc_target = int(kc_target)

    def run(self, X, y=None, seed: int = 0):
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        B = X[:nb]
        mu = B.mean(axis=0)
        sd = B.std(axis=0)
        sd[sd < 1e-8] = 1.0

        def enc(A):
            return (A - mu) / sd

        if self.block in ("auto", "pw"):
            prof = dependence_profile(enc(B))
            b, gap = choose_blocks(prof, rule="gap" if self.block == "auto" else "pw",
                                   c_gap=self.c_gap, r_used=self.r_used, b_max=self.b_max)
            self.profile_ = prof
        else:
            b, gap = int(self.block), int(self.gap)
        if gap == 0:   # pseudo-blocks keep the permutation computation small
            b = max(b, int(math.ceil(self.m0 / self.kc_target)))
        kR, kC, n, m = self.geometry(b, gap)
        alpha = float(self.alpha) if self.alpha is not None else scan_level(self.arl0, n, m)
        p_max = self.p_max or int(max(999, math.ceil(20.0 / alpha) - 1))
        test = ScanPermTest(b, gap, self.bw_mults, self.n_pilot, self.h, p_max, agg=self.agg)
        scales_all = sorted(set([2 ** i for i in range(int(math.log2(self.K)) + 1)] + [self.K]))
        keep = np.tile(np.arange(b) < (b - gap), 1)
        keepR, keepC = np.tile(keep, kR), np.tile(keep, kC)
        self.b_, self.gap_, self.n_, self.m_, self.alpha_ = b, gap, n, m, alpha
        self.b_hat_ = getattr(self, "profile_", {}).get("tau", float(b))
        alarms: List[int] = []
        t = nb + gap
        while t + n + m <= T:
            R = enc(X[t:t + n])[keepR]
            sqR = np.einsum("ij,ij->i", R, R)
            DRR = sq_dists(R)
            wins, DRW, DWW = [], [], []     # retained windows and cached distance blocks
            c = t + n
            alarmed = False
            while c + m <= T:
                C = enc(X[c:c + m])[keepC]
                sqC = np.einsum("ij,ij->i", C, C)
                dr = np.maximum(sqR[:, None] + sqC[None, :] - 2.0 * R @ C.T, 0.0)
                row = [np.maximum(w[1][:, None] + sqC[None, :] - 2.0 * w[0] @ C.T, 0.0) for w in wins]
                for i, blk in enumerate(row):
                    DWW[i].append(blk)
                DWW.append([blk.T for blk in row] + [sq_dists(C)])
                wins.append((C, sqC)); DRW.append(dr)
                if len(wins) > self.K:
                    wins.pop(0); DRW.pop(0); DWW.pop(0)
                    for r_ in DWW:
                        r_.pop(0)
                Kj = len(wins)
                DCC = np.block(DWW)
                DRC = np.hstack(DRW)
                D2 = np.block([[DRR, DRC], [DRC.T, DCC]])
                scales = [s for s in scales_all if s <= Kj]
                out = test.pvalue(D2, kR, kC, Kj, scales, rng)
                if out["p"] <= alpha:
                    alarms.append(c + m - 1)
                    t = c + m
                    alarmed = True
                    break
                c += m
            if not alarmed:
                break
        return np.asarray(alarms, dtype=np.int64)
