"""Two published online change-point detectors used as baselines.

* ``ScanB``  -- online Scan B-statistic, Li, Xie, Dai, Song, Sequential Analysis
  38(4):503-544, 2019 (arXiv:1507.01279).
* ``NEWMA``  -- Keriven, Garreau, Poli, IEEE Trans. Signal Process. 68:3515-3528,
  2020 (arXiv:1805.08061).

Both follow the ``Detector`` interface of ``deck.base`` (causal, ``run`` returns
sorted alarm indices, restart after an alarm).  Neither contains any correction
for temporal dependence: both papers assume i.i.d. pre-change data.
Equation numbers in the comments refer to the respective arXiv versions.

GPU port (PyTorch, CUDA, float64)
---------------------------------
``DECK_DEVICE=cpu`` selects the original NumPy path explicitly; otherwise
``deck.gpu.device()`` is used (it stops with an error when CUDA is missing).  All
random draws (reference-block replacement, null-variance quadruples, random
Fourier features) come from the detector's NumPy generator in the original order,
so both paths see identical draws.

* ``ScanB``: the standardisation, the median heuristic, the Gaussian kernel
  matrices, the null variance (Eq. 3.5) and the per-sample B-statistic (the batched
  kernel blocks of the N reference blocks and the window Y) run on the GPU.  The
  reference-block indices are pre-drawn on the CPU for a chunk of steps, the
  kernel matrix of the rows used in a chunk is built once, and the statistic of
  every step of the chunk is evaluated as one gather.  After an alarm inside a
  chunk the NumPy generator is rewound to the alarm step.
* ``NEWMA``: the standardisation, the median heuristic, the random-feature
  products and the two EWMA recursions (as chunked lower-triangular Toeplitz
  products) run on the GPU.
* Stays on the CPU: the random index arrays, the alarm list, the restart
  bookkeeping, the scalar threshold recursion of NEWMA (running mean and second
  moment, one comparison per sample, arrays of one number per step) and the
  comparison of the Scan-B statistic with its threshold (one chunk of floats).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from . import gpu
from .base import Detector

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _standardise_fit(Z: np.ndarray, eps: float = 1e-8):
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < eps] = 1.0
    return mu, sd


def _median_distance(Z: np.ndarray) -> float:
    """Median of the pairwise Euclidean distances (median heuristic)."""
    sq = np.einsum("ij,ij->i", Z, Z)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * Z @ Z.T, 0.0)
    v = np.sqrt(D2[np.triu_indices(Z.shape[0], k=1)])
    v = v[v > 0]
    return float(np.median(v)) if v.size else 1.0


def _standardise_fit_t(Z, eps: float = 1e-8):
    """GPU version of ``_standardise_fit`` (float64 tensors)."""
    mu = Z.mean(dim=0)
    sd = Z.std(dim=0, unbiased=False)
    sd = torch.where(sd < eps, torch.ones_like(sd), sd)
    return mu, sd


def _median_distance_t(Z) -> float:
    """GPU version of ``_median_distance`` (same rule: positive entries, upper triangle)."""
    D2 = gpu.sq_dists_t(Z)
    n = Z.shape[0]
    iu = torch.triu_indices(n, n, offset=1, device=Z.device)
    v = torch.sqrt(D2[iu[0], iu[1]])
    v = v[v > 0]
    if v.numel() == 0:
        return 1.0
    s, _ = torch.sort(v)
    k = s.numel()
    if k % 2:
        return float(s[k // 2])
    return float(0.5 * (s[k // 2 - 1] + s[k // 2]))


# ===========================================================================
# 1. Scan B-statistic (online)
# ===========================================================================
def _nu(mu: float) -> float:
    """Special function nu of Li et al. (2019), Eq. (4.2)."""
    h = mu / 2.0
    return (2.0 / mu) * (norm.cdf(h) - 0.5) / (h * norm.cdf(h) + norm.pdf(h))


def scanb_arl(b: float, B0: int) -> float:
    """Theorem 4.2, Eq. (4.4): ARL of the online scan B-statistic,
    E[T] = e^{b^2/2}/b * { (2B0-1)/(sqrt(2 pi) B0 (B0-1)) * nu(b sqrt(2(2B0-1)/(B0(B0-1)))) }^{-1}.
    """
    c = (2.0 * B0 - 1.0) / (math.sqrt(2.0 * math.pi) * B0 * (B0 - 1.0))
    arg = b * math.sqrt(2.0 * (2.0 * B0 - 1.0) / (B0 * (B0 - 1.0)))
    return math.exp(b * b / 2.0) / b / (c * _nu(arg))


def scanb_threshold(arl0: float, B0: int) -> float:
    """Invert Eq. (4.4): the b with scanb_arl(b, B0) = arl0 (Brent root-finder
    on the log-ARL, which is monotone increasing in b)."""
    f = lambda b: math.log(scanb_arl(b, B0)) - math.log(arl0)
    return float(brentq(f, 0.5, 15.0, xtol=1e-10))


class ScanB(Detector):
    """Online Scan B-statistic with analytic ARL threshold.

    Parameters
    ----------
    arl0 : target average run length; the threshold b is obtained by inverting
        Theorem 4.2 (Eq. 4.4) unless ``threshold`` is given.
    B0 : block size.  Default 50: the paper uses B0=50 and 200 in its ARL
        study (Fig. 3) and B0=20 in its EDD study (Table 3); no single value is
        recommended.
    N : number of reference blocks.  Default 5 (paper's Fig. 2 examples).
    burnin : samples that form the initial reference pool and fix the feature
        standardisation, the RBF bandwidth (median heuristic, Sec. 3.4) and the
        null variance.  Refreshed after every alarm.
    threshold : override of the analytic threshold b.
    stride : the statistic is evaluated every ``stride`` samples (the blocks are
        updated every sample).  stride=1 is the paper's procedure; stride>1
        only speeds things up and lengthens the realised ARL accordingly.
    var_draws : Monte-Carlo quadruples used to estimate E[h^2] in Eq. (3.5).

    Statistic (Sec. 3.2).  Y = most recent B0 samples; X_1..X_N = reference
    blocks of B0 samples from the pool of past samples.  MMD2_u is the unbiased
    estimator Eq. (2.1) with the h of Eq. (2.2); Z = (1/N) sum_i MMD2_u(X_i,Y)
    (Eq. 3.3); Z' = Z/sqrt(Var Z) with Var Z from Lemma 3.1 (Eq. 3.5); alarm at
    the first t with Z' > b (Eq. 3.4).  Reference blocks are updated as in
    Appendix A: every step the oldest sample of Y moves into the pool and each
    reference block replaces one slot with a sample drawn at random from the
    pool (draws for the N blocks are independent, i.e. with replacement across
    blocks).
    Reset: after an alarm at t the pool, scaling, bandwidth and variance are
    discarded; the next ``burnin`` samples form the new pool.
    """
    name = "Scan-B"
    uses_gpu = True
    CHUNK = 128                     # steps whose statistics are evaluated in one GPU batch
    # cap on the entries of one (chunk, N, B0, B0) kernel gather (about 200 MB in double precision);
    # it shortens the chunk for B0 > 200 alone, and the alarms do not depend on the chunk length
    MAX_GATHER = 26_000_000

    def __init__(self, arl0: float = 5000.0, B0: int = 50, N: int = 5,
                 burnin: int = 300, threshold: Optional[float] = None,
                 stride: int = 1, var_draws: int = 50000):
        if B0 < 2:
            raise ValueError("B0 must be >= 2")
        if burnin < N * B0:
            raise ValueError("burnin must be >= N*B0")
        self.arl0 = float(arl0)
        self.B0 = int(B0)
        self.N = int(N)
        self.burnin = int(burnin)
        self.stride = int(stride)
        self.var_draws = int(var_draws)
        self.b = float(threshold) if threshold is not None else scanb_threshold(self.arl0, self.B0)

    # -- null variance of Z_{B0,t}, Lemma 3.1 / Eq. (3.5) ----------------
    def _null_sd(self, P: np.ndarray, sigma: float, rng) -> float:
        n = P.shape[0]
        sq = np.einsum("ij,ij->i", P, P)
        K = np.exp(-np.maximum(sq[:, None] + sq[None, :] - 2.0 * P @ P.T, 0.0)
                   / (2.0 * sigma ** 2))
        # E[h^2(x,x',y,y')], h = k(x,x')+k(y,y')-k(x,y')-k(x',y): random
        # quadruples of distinct pool indices (pool assumed i.i.d.)
        q = rng.integers(0, n, size=(self.var_draws, 4))
        ok = ((q[:, 0] != q[:, 1]) & (q[:, 0] != q[:, 2]) & (q[:, 0] != q[:, 3])
              & (q[:, 1] != q[:, 2]) & (q[:, 1] != q[:, 3]) & (q[:, 2] != q[:, 3]))
        q = q[ok]
        x, xp, y, yp = q.T
        Eh2 = np.mean((K[x, xp] + K[y, yp] - K[x, yp] - K[xp, y]) ** 2)
        # Cov[h(x,x',y,y'), h(x'',x''',y,y')]: given (y,y') the two h are
        # independent with mean a(y,y') = E[h|y,y'] (the doubly centred kernel),
        # and E h = 0, hence Cov = E[a^2].
        Ko = K.copy()
        np.fill_diagonal(Ko, 0.0)
        m = Ko.sum(1) / (n - 1)
        c = Ko.sum() / (n * (n - 1))
        A = K - m[:, None] - m[None, :] + c
        np.fill_diagonal(A, 0.0)
        Ea2 = (A ** 2).sum() / (n * (n - 1))
        B0, N = self.B0, self.N
        var = (2.0 / (B0 * (B0 - 1.0))) * (Eh2 / N + (N - 1.0) / N * Ea2)
        return math.sqrt(max(var, 1e-300))

    def _null_sd_t(self, P, sigma: float, rng) -> float:
        """GPU version of ``_null_sd``; the quadruples are drawn by the NumPy generator."""
        n = P.shape[0]
        D2 = gpu.sq_dists_t(P)
        K = torch.exp(-D2 / (2.0 * sigma ** 2))
        q = rng.integers(0, n, size=(self.var_draws, 4))
        ok = ((q[:, 0] != q[:, 1]) & (q[:, 0] != q[:, 2]) & (q[:, 0] != q[:, 3])
              & (q[:, 1] != q[:, 2]) & (q[:, 1] != q[:, 3]) & (q[:, 2] != q[:, 3]))
        q = torch.as_tensor(q[ok], dtype=torch.long, device=P.device)
        x, xp, y, yp = q.T
        Eh2 = float(torch.mean((K[x, xp] + K[y, yp] - K[x, yp] - K[xp, y]) ** 2))
        Ko = K.clone()
        Ko.fill_diagonal_(0.0)
        m = Ko.sum(dim=1) / (n - 1)
        c = Ko.sum() / (n * (n - 1))
        A = K - m[:, None] - m[None, :] + c
        A.fill_diagonal_(0.0)
        Ea2 = float((A ** 2).sum() / (n * (n - 1)))
        B0, N = self.B0, self.N
        var = (2.0 / (B0 * (B0 - 1.0))) * (Eh2 / N + (N - 1.0) / N * Ea2)
        return math.sqrt(max(var, 1e-300))

    def _zstat_chunk(self, Xs, ir, iy, inv2s2: float):
        """Z' numerator Z of Eq. (3.3) for a chunk of steps.

        ir: (C,N,B0) rows of Xs forming the reference blocks at each step;
        iy: (C,B0) rows of Xs forming the window Y (in slot order).  The kernel
        matrix is built once for the distinct rows of the chunk."""
        B0 = self.B0
        allr = np.concatenate([ir.ravel(), iy.ravel()])
        u, inv = np.unique(allr, return_inverse=True)
        inv = inv.reshape(-1)
        nr = ir.size
        Xu = Xs[torch.as_tensor(u, dtype=torch.long, device=Xs.device)]
        Ku = torch.exp(-gpu.sq_dists_t(Xu) * inv2s2)
        ir_t = torch.as_tensor(inv[:nr].reshape(ir.shape), dtype=torch.long, device=Xs.device)
        iy_t = torch.as_tensor(inv[nr:].reshape(iy.shape), dtype=torch.long, device=Xs.device)
        Gxx = Ku[ir_t[:, :, :, None], ir_t[:, :, None, :]]                    # (C,N,B0,B0)
        Gxy = Ku[ir_t[:, :, :, None], iy_t[:, None, None, :]]                 # (C,N,B0,B0)
        Gyy = Ku[iy_t[:, :, None], iy_t[:, None, :]]                          # (C,B0,B0)
        d = B0 * (B0 - 1.0)
        sxx = (Gxx.sum(dim=(2, 3)) - B0) / d                                   # unit diagonals
        syy = (Gyy.sum(dim=(1, 2)) - B0) / d
        sxy = (Gxy.sum(dim=(2, 3)) - torch.diagonal(Gxy, dim1=2, dim2=3).sum(dim=2)) / d
        return (sxx + syy[:, None] - 2.0 * sxy).mean(dim=1)                    # Eq. (3.3), (2.1)

    def _run_gpu(self, X: np.ndarray, seed: int) -> np.ndarray:
        Xt = gpu.to_dev(X)
        T = Xt.shape[0]
        rng = np.random.default_rng(seed)
        B0, N, bn = self.B0, self.N, self.burnin
        alarms = []
        start = 0
        while start + bn + B0 <= T:
            mu, sd = _standardise_fit_t(Xt[start:start + bn])
            Xs = (Xt[start:] - mu) / sd
            L = Xs.shape[0]
            pool0 = Xs[:bn]
            sigma = _median_distance_t(pool0)
            sdZ = self._null_sd_t(pool0, sigma, rng)
            inv2s2 = 1.0 / (2.0 * sigma ** 2)
            ref_idx = rng.choice(bn, N * B0, replace=False).reshape(N, B0).astype(np.int64)
            y_idx = np.zeros(B0, dtype=np.int64)
            fired = None
            k = bn
            C = int(max(1, min(self.CHUNK, self.MAX_GATHER // (N * B0 * B0))))
            while k < L and fired is None:
                state = rng.bit_generator.state
                k_end = min(L, k + C)
                snaps_r, snaps_y, ks = [], [], []
                for kk in range(k, k_end):
                    j = kk - bn
                    slot = j % B0
                    if j >= B0:
                        ref_idx[:, slot] = rng.integers(0, kk - B0 + 1, N)
                    y_idx[slot] = kk
                    if j + 1 < B0 or j % self.stride:
                        continue
                    snaps_r.append(ref_idx.copy())
                    snaps_y.append(y_idx.copy())
                    ks.append(kk)
                if ks:
                    Z = self._zstat_chunk(Xs, np.stack(snaps_r), np.stack(snaps_y), inv2s2)
                    hit = np.nonzero((Z / sdZ).cpu().numpy() > self.b)[0]            # Eq. (3.4)
                    if hit.size:
                        fired = ks[int(hit[0])]
                        # rewind the generator to the alarm step (draws after it were not made)
                        rng.bit_generator.state = state
                        for kk in range(k, fired + 1):
                            j = kk - bn
                            if j >= B0:
                                rng.integers(0, kk - B0 + 1, N)
                k = k_end
            if fired is None:
                break
            fired = start + fired
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if gpu.device() is not None:
            return self._run_gpu(X, seed)
        return self._run_cpu(X, seed)

    def _run_cpu(self, X: np.ndarray, seed: int) -> np.ndarray:
        T, _ = X.shape
        rng = np.random.default_rng(seed)
        B0, N, bn = self.B0, self.N, self.burnin
        alarms = []
        start = 0
        while start + bn + B0 <= T:
            # ---- (re)initialisation from the burn-in pool -------------------
            mu, sd = _standardise_fit(X[start:start + bn])
            Xs = (X[start:] - mu) / sd                       # standardised segment
            pool0 = Xs[:bn]
            sigma = _median_distance(pool0)
            sdZ = self._null_sd(pool0, sigma, rng)
            inv2s2 = 1.0 / (2.0 * sigma ** 2)
            refs = pool0[rng.choice(bn, N * B0, replace=False)].reshape(N, B0, -1).copy()
            Y = np.empty((B0, Xs.shape[1]))
            fired = None
            for k in range(bn, Xs.shape[0]):                 # k = index inside the segment
                j = k - bn
                slot = j % B0
                if j >= B0:                                  # Y full: oldest sample -> pool
                    P = k - B0 + 1                           # pool = Xs[0 : k-B0+1]
                    refs[:, slot] = Xs[rng.integers(0, P, N)]
                Y[slot] = Xs[k]
                if j + 1 < B0 or j % self.stride:
                    continue
                # ---- statistic Z' ---------------------------------------
                sqr = np.einsum("nbd,nbd->nb", refs, refs)
                sqy = np.einsum("bd,bd->b", Y, Y)
                Gxx = np.exp(-np.maximum(sqr[:, :, None] + sqr[:, None, :]
                                         - 2.0 * refs @ refs.transpose(0, 2, 1), 0.0) * inv2s2)
                Gxy = np.exp(-np.maximum(sqr[:, :, None] + sqy[None, None, :]
                                         - 2.0 * refs @ Y.T, 0.0) * inv2s2)
                Gyy = np.exp(-np.maximum(sqy[:, None] + sqy[None, :] - 2.0 * Y @ Y.T, 0.0) * inv2s2)
                d = B0 * (B0 - 1.0)
                sxx = (Gxx.sum((1, 2)) - B0) / d             # unit diagonals
                syy = (Gyy.sum() - B0) / d
                sxy = (Gxy.sum((1, 2)) - np.trace(Gxy, axis1=1, axis2=2)) / d
                Z = np.mean(sxx + syy - 2.0 * sxy)           # Eq. (3.3), (2.1)
                if Z / sdZ > self.b:                         # Eq. (3.4)
                    fired = start + k
                    break
            if fired is None:
                break
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)


# ===========================================================================
# 2. NEWMA
# ===========================================================================
@lru_cache(maxsize=None)
def newma_forgetting_factors(B: int, n_grid: int = 2000):
    """(lambda, Lambda) of NEWMA for window size B, Sec. 3.3.

    For Lambda in (1/(B+1), 1), lambda_{Lambda,B} is the unique lambda < 1/(B+1)
    with lambda (1-lambda)^B = Lambda (1-Lambda)^B (equivalent to
    log(Lambda/lambda)/log((1-lambda)/(1-Lambda)) = B).  Lambda* minimises
        [ sqrt(lambda+Lambda) + (1-lambda)^{2B} - (1-Lambda)^{2B} ]
        / [ (1-lambda)^B - (1-Lambda)^B ]                       (Sec. 3.3)
    over a fine grid (the paper uses an exhaustive grid search)."""
    f = lambda x: x * (1.0 - x) ** B
    xs = 1.0 / (B + 1.0)

    def lam_of(L):
        return brentq(lambda x: f(x) - f(L), 1e-12, xs, xtol=1e-14)

    best = (np.inf, None, None)
    for L in np.linspace(xs, 1.0, n_grid + 2)[1:-1]:
        if L <= xs * 1.0005:
            continue
        if f(L) <= f(1e-12):          # no admissible lambda (Lambda too close to 1)
            continue
        lam = lam_of(L)
        den = (1 - lam) ** B - (1 - L) ** B
        if den <= 0:
            continue
        obj = (math.sqrt(lam + L) + (1 - lam) ** (2 * B) - (1 - L) ** (2 * B)) / den
        if obj < best[0]:
            best = (obj, lam, L)
    return float(best[1]), float(best[2])


class NEWMA(Detector):
    """NEWMA with random Fourier features and the adaptive threshold.

    Parameters
    ----------
    B : window size (default 50; the paper uses B=250 and B=150 in its
        experiments, but gives no default).  Fixes (lambda, Lambda) by Sec. 3.3.
    m_rff : number of complex random Fourier features.  None -> the paper's
        rule m = (1/4)(Lambda+lambda)^-2 (Sec. 6, "Effects of the
        hyperparameters"), at least 100.  The real embedding has 2m coordinates.
    arl0 : target false-alarm level.  The adaptive threshold of Sec. 5.3
        (Fig. 7) flags S_t^2 >= mu_t + a sigma_t with a the Gaussian quantile;
        we set a = Phi^{-1}(1 - 1/arl0) (a per-sample false-alarm probability
        1/arl0; the paper's own example is a=1.64 for 5%).  Because S_t^2 is
        not Gaussian this is only a heuristic target (the paper says so).
    a : directly set the coefficient a (overrides arl0).
    alpha : learning rate of the online mean/second-moment estimates (Fig. 7).
        The paper does not give a value; default 0.002.
    burnin : samples used for feature standardisation, bandwidth (median
        trick, Sec. 4.2) and as warm-up (they are replayed through the EWMAs;
        no alarm is possible before they have been consumed).
    Reset: after an alarm the EWMAs, the threshold estimator, the scaling,
    bandwidth and random features are re-initialised from the next ``burnin``
    samples; alarms are possible again only after that warm-up.

    Algorithm (Alg. 3): z_t = (1-lambda) z_{t-1} + lambda psi(x_t),
    z'_t = (1-Lambda) z'_{t-1} + Lambda psi(x_t), statistic S_t = ||z'_t - z_t||.
    psi(x) = m^-1/2 (exp(i w_j.x))_j, w_j ~ N(0, sigma^-2 I) (Eq. 4), which
    approximates the Gaussian kernel exp(-|x-x'|^2/(2 sigma^2)); sigma = median
    pairwise distance of the standardised burn-in.
    """
    name = "NEWMA"
    uses_gpu = True
    CHUNK = 256                     # samples per Toeplitz block of the EWMA recursions

    def __init__(self, B: int = 50, m_rff: Optional[int] = None, arl0: float = 5000.0,
                 a: Optional[float] = None, alpha: float = 0.002, burnin: int = 300):
        self.B = int(B)
        self.lam, self.Lam = newma_forgetting_factors(self.B)
        self.m_rff = int(m_rff) if m_rff is not None else \
            max(100, int(math.ceil(0.25 / (self.lam + self.Lam) ** 2)))
        self.arl0 = float(arl0)
        self.a = float(a) if a is not None else float(norm.ppf(1.0 - 1.0 / self.arl0))
        self.alpha = float(alpha)
        self.burnin = int(burnin)
        if self.burnin <= 2 * self.B:
            raise ValueError("burnin must exceed 2B")

    @staticmethod
    def _ewma_blocks(rate: float, C: int, dev):
        """Lower-triangular Toeplitz matrix rate*(1-rate)^(i-j) and the decay (1-rate)^(i+1)."""
        i = torch.arange(C, dtype=torch.float64, device=dev)
        diff = i[:, None] - i[None, :]
        Lm = torch.where(diff >= 0, rate * torch.pow(1.0 - rate, diff.clamp(min=0.0)),
                         torch.zeros((), dtype=torch.float64, device=dev))
        return Lm, torch.pow(1.0 - rate, i + 1.0)

    def _run_gpu(self, X: np.ndarray, seed: int) -> np.ndarray:
        dev = gpu.device()
        Xt = gpu.to_dev(X)
        T, D = X.shape
        rng = np.random.default_rng(seed)
        bn, B, lam, Lam, al, a = self.burnin, self.B, self.lam, self.Lam, self.alpha, self.a
        Cs = self.CHUNK
        Ll, pl = self._ewma_blocks(lam, Cs, dev)
        LL, pL = self._ewma_blocks(Lam, Cs, dev)
        alarms = []
        start = 0
        while start + bn < T:
            mu, sd = _standardise_fit_t(Xt[start:start + bn])
            Xs = (Xt[start:] - mu) / sd
            L = Xs.shape[0]
            sigma = _median_distance_t(Xs[:bn])
            W = rng.standard_normal((D, self.m_rff)) / sigma
            Wt = gpu.to_dev(W)
            scale = 1.0 / math.sqrt(self.m_rff)

            def psi(Z):                                   # real form of the complex embedding
                A = Z @ Wt
                return torch.cat([torch.cos(A), torch.sin(A)], dim=-1) * scale

            z = zp = psi(Xs[:bn]).mean(dim=0)             # z_0 = z'_0
            m1 = m2 = 0.0
            n_upd = 0
            fired = None
            k0 = 0
            while k0 < L and fired is None:
                c = min(Cs, L - k0)
                P = psi(Xs[k0:k0 + c])
                zc = Ll[:c, :c] @ P + pl[:c, None] * z    # z_k = (1-lam) z_{k-1} + lam psi_k
                zpc = LL[:c, :c] @ P + pL[:c, None] * zp
                z, zp = zc[-1], zpc[-1]
                d = zpc - zc
                S2s = (d * d).sum(dim=1).cpu().numpy()
                for i in range(c):
                    k = k0 + i
                    if k < 2 * B:                         # EWMAs not yet "applicable"
                        continue
                    S2 = float(S2s[i])
                    n_upd += 1
                    r = max(al, 1.0 / n_upd)              # bias-corrected start (deviation)
                    m1 = (1.0 - r) * m1 + r * S2          # Fig. 7
                    m2 = (1.0 - r) * m2 + r * S2 * S2
                    if k >= bn and S2 >= m1 + a * math.sqrt(max(m2 - m1 * m1, 0.0)):
                        fired = start + k
                        break
                k0 += c
            if fired is None:
                break
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if gpu.device() is not None:
            return self._run_gpu(X, seed)
        return self._run_cpu(X, seed)

    def _run_cpu(self, X: np.ndarray, seed: int) -> np.ndarray:
        T, D = X.shape
        rng = np.random.default_rng(seed)
        bn, B, lam, Lam, al, a = self.burnin, self.B, self.lam, self.Lam, self.alpha, self.a
        alarms = []
        start = 0
        while start + bn < T:
            mu, sd = _standardise_fit(X[start:start + bn])
            Xs = (X[start:] - mu) / sd
            sigma = _median_distance(Xs[:bn])
            W = rng.standard_normal((D, self.m_rff)) / sigma
            scale = 1.0 / math.sqrt(self.m_rff)

            def psi(Z):                                   # real form of the complex embedding
                A = Z @ W
                return np.concatenate([np.cos(A), np.sin(A)], axis=-1) * scale

            Psi = psi(Xs[:bn])
            z = zp = Psi.mean(axis=0)                     # z_0 = z'_0
            m1 = m2 = 0.0
            n_upd = 0
            fired = None
            for k in range(Xs.shape[0]):
                p = Psi[k] if k < bn else psi(Xs[k])
                z = (1.0 - lam) * z + lam * p
                zp = (1.0 - Lam) * zp + Lam * p
                if k < 2 * B:                             # EWMAs not yet "applicable"
                    continue
                d = zp - z
                S2 = float(d @ d)
                n_upd += 1
                r = max(al, 1.0 / n_upd)                  # bias-corrected start (deviation)
                m1 = (1.0 - r) * m1 + r * S2              # Fig. 7
                m2 = (1.0 - r) * m2 + r * S2 * S2
                if k >= bn and S2 >= m1 + a * math.sqrt(max(m2 - m1 * m1, 0.0)):
                    fired = start + k
                    break
            if fired is None:
                break
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)
