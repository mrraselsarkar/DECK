"""Recent label-free (unsupervised) drift / change detectors used as baselines.

* ``QTEWMA``      -- QT-EWMA, Frittoli, Carrera, Boracchi, "Nonparametric and Online
  Change Detection in Multivariate Datastreams Using QuantTree", IEEE Trans.
  Knowl. Data Eng. 35(8):8328-8342, Aug. 2023 (early access 2022),
  DOI 10.1109/TKDE.2022.3201635, arXiv:2208.14801.
* ``QuantTreeCD`` -- QuantTree in batch mode, Boracchi, Carrera, Cervellera,
  Maccio, "QuantTree: Histograms for Change Detection in Multivariate Data
  Streams", Proc. 35th ICML, PMLR 80:639-648, 2018.
* ``EIkMeans``    -- EI-kMeans, Liu, Lu, Zhang, "Concept Drift Detection via Equal
  Intensity k-Means Space Partitioning", IEEE Trans. Cybern. 51(6):3198-3211,
  Jun. 2021, DOI 10.1109/TCYB.2020.2983962, arXiv:2004.11587.

Official code
-------------
* QuantTree / QT-EWMA: https://github.com/diegocarrera89/quantTree (commit
  13b8d2a5f241cb465535bc609677116d3ad0fc9c, "Update README.md", 2023-07-25;
  ``quanttree/quanttree_src.py``, ``quanttree/qtewma_src.py``).  Its licence is
  "NonCommercial-ShareAlike" (Politecnico di Milano, LICENSE.pdf); the code below
  is a re-implementation of the algorithms (tree construction, bin lookup, EWMA
  recursion, target probabilities, threshold rule) following the paper and that
  code, not a copy.  The pre-computed threshold files of the repository are NOT
  used (they exist only for a few (N, K, ARL0) settings); thresholds are
  re-simulated here with the paper's procedure.
* EI-kMeans: https://github.com/Anjin-Liu/TCYB2019-EIkMeansDriftDetection (HEAD of
  master at the time of writing: eb998298e7ef49a832af12d9718f81d575ef7811,
  2020-07-26; ``EIkMeans_lib.py``).  No licence file was found.  Ported.

All detectors follow ``deck.base.Detector``.  They never use labels.  The stream is
processed causally: a reference (training) set is taken from the segment start,
and after an alarm at t a new segment starts at t+1 (new reference from the
samples that follow the alarm).  The raw stream ``X`` is never copied as a whole
(only slices), so 60k x 3600 float32 streams stay cheap in memory.
"""
from __future__ import annotations

import os
from typing import Optional, Dict, Tuple

import numpy as np
import torch
from scipy.signal import lfilter

from .base import Detector
from . import gpu

# GPU use (gpu-compute rule): the Monte Carlo threshold simulations of QT-EWMA and
# QuantTree, the PCA of EI-kMeans and its greedy-initialisation distance matrix run
# on CUDA.  Kept on the CPU: QuantTree construction and bin lookup (K-1 quantile
# cuts and comparisons), the EWMA recursion of QT-EWMA over one stream (a linear
# filter on at most 4,096 x K numbers per chunk), the k-means fit of EI-kMeans on
# at most 2,000 x 50 numbers and its chi-square tests on 2 x k tables.

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_recent_cache")


def _fit_std(Z: np.ndarray, eps: float = 1e-8):
    Z = np.asarray(Z, dtype=np.float64)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < eps] = 1.0
    return mu, sd


# ===========================================================================
# QuantTree histogram (Boracchi et al. 2018, Alg. 1; official code
# quanttree_src.QuantTreePartitioning)
# ===========================================================================
class _QuantTree:
    """QuantTree partition with K bins of uniform target probability.

    Each of the K-1 leaves is created by (i) choosing a coordinate uniformly at
    random among all d, (ii) choosing the lower or the upper tail with prob. 1/2,
    (iii) cutting at the empirical quantile such that the leaf receives
    round(p~ * #available) of the still unassigned training points, with
    p~ = pi_j / (1 - sum_{i<j} pi_i).  The last bin is the remainder.
    """

    def __init__(self, K: int):
        self.K = int(K)

    def build(self, data: np.ndarray, rng: np.random.Generator):
        n, d = data.shape
        K = self.K
        pi = np.full(K, 1.0 / K)
        self.dim = np.zeros(K - 1, dtype=np.int64)
        self.lo = np.full(K - 1, -np.inf)
        self.hi = np.full(K - 1, np.inf)
        self.side = np.zeros(K - 1, dtype=np.int64)       # -1 lower tail, +1 upper tail
        lim_lo = np.full(d, -np.inf)
        lim_hi = np.full(d, np.inf)
        avail = np.arange(n)
        for j in range(K - 1):
            i_dim = int(rng.integers(d))
            x = np.asarray(data[avail, i_dim], dtype=np.float64)
            order = np.argsort(x, kind="stable")
            xs = x[order]
            p_t = pi[j] / (1.0 - pi[:j].sum())
            L = max(int(np.round(p_t * avail.size)), 1)
            L = min(L, avail.size)
            self.dim[j] = i_dim
            if rng.random() < 0.5:
                self.lo[j], self.hi[j], self.side[j] = lim_lo[i_dim], xs[L - 1], -1
                lim_lo[i_dim] = xs[L - 1]
                taken = order[:L]
            else:
                self.lo[j], self.hi[j], self.side[j] = xs[-L], lim_hi[i_dim], 1
                lim_hi[i_dim] = xs[-L]
                taken = order[-L:]
            keep = np.ones(avail.size, dtype=bool)
            keep[taken] = False
            avail = avail[keep]
        return self

    def bins(self, data: np.ndarray) -> np.ndarray:
        """Bin index (0..K-1) of every row (same cell conventions as the official code)."""
        m = data.shape[0]
        out = np.full(m, self.K - 1, dtype=np.int64)
        todo = np.arange(m)
        for j in range(self.K - 1):
            if todo.size == 0:
                break
            x = np.asarray(data[todo, self.dim[j]], dtype=np.float64)
            if self.side[j] == -1:
                hit = (self.lo[j] < x) & (x <= self.hi[j])
            else:
                hit = (self.lo[j] <= x) & (x < self.hi[j])
            out[todo[hit]] = j
            todo = todo[~hit]
        return out


def _dirichlet_sticks(K: int, N: int, S: int, gen: torch.Generator) -> torch.Tensor:
    """S draws of (p_1..p_K) ~ Dirichlet(N/K,...,N/K, N/K+1) -- Proposition 1 of
    Frittoli et al. 2023 (stick-breaking construction, their Eq. (9)-(14)), on the GPU.
    Beta(a, c) draws are X/(X+Y) with X ~ Gamma(a), Y ~ Gamma(c)."""
    dev = gpu.device()
    g = np.full(K, N / K)
    g[-1] += 1.0
    tail = np.cumsum(g[::-1])[::-1]                  # sum_{k>=j} g_k
    p = torch.empty((S, K), dtype=torch.float64, device=dev)
    rest = torch.ones(S, dtype=torch.float64, device=dev)
    for j in range(K - 1):
        q = _beta(float(g[j]), float(tail[j + 1]), S, gen)
        p[:, j] = rest * q
        rest = rest * (1.0 - q)
    p[:, K - 1] = rest
    return p


def _beta(a: float, c: float, S: int, gen: torch.Generator) -> torch.Tensor:
    dev = gpu.device()
    x = torch._standard_gamma(torch.full((S,), a, dtype=torch.float64, device=dev), generator=gen)
    y = torch._standard_gamma(torch.full((S,), c, dtype=torch.float64, device=dev), generator=gen)
    return x / (x + y)


# ===========================================================================
# QT-EWMA thresholds (Sec. 4.2 of Frittoli et al.)
# ===========================================================================
def qtewma_threshold_table(K: int, N: int, lam: float, arl0s=(5000, 20000, 100000),
                           S: int = 1_000_000, L: int = 3000, seed: int = 12345,
                           deg: int = 5, verbose: bool = False) -> Dict[float, np.ndarray]:
    """Time-dependent thresholds {h_t} of QT-EWMA by Monte Carlo.

    Following Sec. 4.2: for S simulated reference histograms the bin-probability
    vector is drawn from the Dirichlet law of Proposition 1; each simulated stream
    draws bin indices from Multinomial(p); T_t is computed with Eq. (6)-(7).
    h_t is the empirical (1-alpha)-quantile (alpha = 1/ARL0) of T_t among the
    streams whose statistic never exceeded the earlier thresholds (Eq. 16).
    The raw h_t, t = 1..L, are smoothed by a polynomial in 1/t (as the paper does),
    which also extrapolates to t > L.  Returns {arl0: polynomial coefficients
    (highest power first, in x = 1/t)}.  One simulation serves all ``arl0s``
    (each with its own survivor set).  Results are cached on disk
    (deck/_recent_cache).

    Deviation from the paper: L = 3000 (paper 5000; S = 1e6 as in the paper), a
    cost compromise; with alpha = 1e-5 the raw per-t quantile is still noisy (10 exceedances)
    and relies on the polynomial smoothing.  Use the empirical ARL0 test in
    tests/test_baselines_recent.py to check the realised false-alarm behaviour.
    """
    arl0s = tuple(float(a) for a in arl0s)
    key = f"qtewma_gpu_K{K}_N{N}_lam{lam:.5f}_S{S}_L{L}_s{seed}_d{deg}_a" + "-".join(str(int(a)) for a in arl0s)
    path = os.path.join(_CACHE_DIR, key + ".npz")
    if os.path.isfile(path):
        z = np.load(path)
        return {a: z[f"c{int(a)}"] for a in arl0s}
    dev = gpu.device()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    pit = np.full(K, N / (N + 1.0) / K)
    pit[-1] = (N / K + 1.0) / (N + 1.0)                    # Eq. (5)
    ipi = torch.as_tensor(1.0 / pit, dtype=torch.float32, device=dev)
    pit32 = torch.as_tensor(pit, dtype=torch.float32, device=dev)
    p = _dirichlet_sticks(K, N, S, gen)
    cum = torch.cumsum(p, dim=1).to(torch.float32)
    del p
    D = torch.zeros((S, K), dtype=torch.float32, device=dev)    # D = Z - pi~
    alive = {a: torch.ones(S, dtype=torch.bool, device=dev) for a in arl0s}
    h = {a: np.empty(L) for a in arl0s}
    rows = torch.arange(S, device=dev)
    for t in range(L):
        u = torch.rand(S, generator=gen, dtype=torch.float32, device=dev)
        j = (u[:, None] > cum).sum(dim=1).clamp_(max=K - 1)
        D.mul_(1.0 - lam)
        D.sub_(lam * pit32)
        D[rows, j] += lam
        T = (D * D) @ ipi
        for a in arl0s:
            m = alive[a]
            Tm = T[m]
            n = Tm.numel()
            kth = min(max(int(np.ceil((1.0 - 1.0 / a) * n)) - 1, 0), n - 1)
            ht = float(torch.kthvalue(Tm, kth + 1).values)
            h[a][t] = ht
            m &= (T <= ht)
        if verbose and t % 500 == 0:
            print("  qtewma thr t=%d alive=%s" % (t, {int(a): int(alive[a].sum()) for a in arl0s}), flush=True)
    del D, cum, alive
    tt = np.arange(1, L + 1, dtype=np.float64)
    out = {}
    for a in arl0s:
        # fit on t >= 3 (T_1, T_2 are almost deterministic lattices); evaluate with clamped t
        sel = tt >= 3
        out[a] = np.polyfit(1.0 / tt[sel], h[a][sel], deg)
        out[a] = np.concatenate([out[a]])                  # keep dtype
    os.makedirs(_CACHE_DIR, exist_ok=True)
    np.savez(path, **{f"c{int(a)}": out[a] for a in arl0s}, **{f"raw{int(a)}": h[a] for a in arl0s})
    return out


class QTEWMA(Detector):
    """QT-EWMA: online, label-free, ARL0-controlled QuantTree-EWMA detector.

    Algorithm (Alg. 1 of the paper).  A QuantTree histogram with K equiprobable
    bins is fitted on a reference set TR of N samples.  For each new sample x_t
    the indicator vector y_t of its bin is computed, Z_t = (1-lam) Z_{t-1} +
    lam y_t with Z_0 = pi~ (Eq. 6), pi~_j = N/((N+1)K) (j<K) and pi~_K =
    (N/K+1)/(N+1) (Eq. 5), and T_t = sum_j (Z_{j,t}-pi~_j)^2 / pi~_j (Eq. 7).
    Alarm at the first t with T_t > h_t.  The law of T_t under no change does not
    depend on the data distribution or the dimension, so h_t (a function of
    t, K, N, lam, ARL0 only) is computed once by Monte Carlo such that the alarm
    probability at each t, given no earlier alarm, equals alpha = 1/ARL0
    (Eq. 16, Sec. 4.2); see ``qtewma_threshold_table``.

    Parameters
    ----------
    arl0 : target in-control ARL in samples.
    K : number of bins (paper: 32; 16-32 best for N>=512, Fig. 1).
    N : reference size (paper: 64..4096; must be >= burnin).  Default 1000.
    lam : EWMA weight.  The paper text leaves it open; the official demo uses
        0.03 (default).
    min_tstar : no alarm before t >= min_tstar after monitoring starts (official
        code default 5).
    burnin : samples at the segment start that define the standardisation.
        QuantTree is invariant to per-feature monotone maps, so this is only the
        project convention (no effect on the result).
    mc_sims, mc_len : Monte-Carlo size for the thresholds (see
        ``qtewma_threshold_table``).
    Reset: after an alarm at t, the next N samples (t+1..t+N) form the new
    reference (new random QuantTree, Z_0 reset, t restarts at 1 so the h_t
    schedule starts afresh); monitoring resumes at t+N+1.
    Deviations: thresholds simulated with S=1e6, L=3000 and degree-5 polynomial
    smoothing in 1/t (paper: 1e6, 5000, polynomial of unspecified degree); the
    mixed piecewise fit of the repository is not used; the official code indexes
    thresholds from 0 whereas here t is 1-based as in the paper.
    """
    name = "QT-EWMA"
    supervised = False
    uses_gpu = True

    def __init__(self, arl0: float = 5000.0, K: int = 32, N: int = 1000,
                 lam: float = 0.03, min_tstar: int = 5, burnin: int = 300,
                 mc_sims: int = 1_000_000, mc_len: int = 3000):
        if N < burnin:
            raise ValueError("N must be >= burnin")
        self.arl0 = float(arl0)
        self.K = int(K)
        self.N = int(N)
        self.lam = float(lam)
        self.min_tstar = int(min_tstar)
        self.burnin = int(burnin)
        self.mc_sims = int(mc_sims)
        self.mc_len = int(mc_len)
        self._coef = None

    def _coeffs(self):
        if self._coef is None:
            # always simulate the three standard targets together (one cache file per
            # (K, N, lam)); a non-standard arl0 is added to the set
            std = tuple(sorted({5000.0, 20000.0, 100000.0, self.arl0}))
            self._coef = qtewma_threshold_table(self.K, self.N, self.lam, std,
                                                self.mc_sims, self.mc_len)[self.arl0]
        return self._coef

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        X = np.asarray(X) if not isinstance(X, np.ndarray) else X
        T = X.shape[0]
        rng = np.random.default_rng(seed)
        K, N, lam = self.K, self.N, self.lam
        coef = self._coeffs()
        pit = np.full(K, N / (N + 1.0) / K)
        pit[-1] = (N / K + 1.0) / (N + 1.0)
        ipi = 1.0 / pit
        keep = 1.0 - lam
        lpi = lam * pit
        alarms = []
        start = 0
        CH = 4096
        while start + N < T:
            tree = _QuantTree(K).build(X[start:start + N], rng)
            zi = np.zeros((1, K))
            t = 0                                          # 1-based monitoring time
            fired = None
            pos = start + N
            while pos < T and fired is None:
                end = min(pos + CH, T)
                b = tree.bins(X[pos:end])
                tt = np.arange(t + 1, t + 1 + (end - pos), dtype=np.float64)
                h = np.polyval(coef, 1.0 / tt)
                # Eq. (6) in closed form over the chunk: D = Z - pi~ obeys
                # D_t = (1-lam) D_{t-1} + lam (e_{b_t} - pi~), a first-order linear filter.
                oh = np.zeros((end - pos, K))
                oh[np.arange(end - pos), b] = 1.0
                oh -= pit
                Dc, zf = lfilter([lam], [1.0, -keep], oh, axis=0, zi=zi)
                zi = zf
                Tc = (Dc * Dc) @ ipi
                bad = Tc > h
                if t < self.min_tstar:                      # t counts samples before this chunk
                    bad[:max(self.min_tstar - t - 1, 0)] = False
                if bad.any():
                    fired = pos + int(np.argmax(bad))
                    break
                t += end - pos
                pos = end
            if fired is None:
                break
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)


# ===========================================================================
# QuantTree, batch mode (ICML 2018)
# ===========================================================================
_QT_THR_CACHE: Dict[Tuple, float] = {}


def quanttree_pearson_threshold(K: int, N: int, nu: int, alpha: float, S: int = 1_000_000,
                                seed: int = 777) -> float:
    """(1-alpha)-quantile of the Pearson statistic of a QuantTree histogram under H0.

    Distribution-free (Boracchi et al. 2018, Thm. 1): bin probabilities
    p ~ Dirichlet(N/K,...,N/K+1) (Frittoli et al. 2023, Prop. 1, which is the
    exact law for the uniform QuantTree), batch counts y | p ~ Multinomial(nu, p),
    statistic sum_j (y_j - nu/K)^2 / (nu/K).  Simulated with S draws instead of
    the training-set based simulation of the original; no polynomial smoothing."""
    key = (K, N, nu, round(alpha, 12), S, seed)
    if key in _QT_THR_CACHE:
        return _QT_THR_CACHE[key]
    dev = gpu.device()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    g = np.full(K, N / K)
    g[-1] += 1.0
    tail = np.cumsum(g[::-1])[::-1]
    nleft = torch.full((S,), float(nu), dtype=torch.float64, device=dev)
    stat = torch.zeros(S, dtype=torch.float64, device=dev)
    e = nu / K
    for j in range(K - 1):
        q = _beta(float(g[j]), float(tail[j + 1]), S, gen)   # conditional bin prob. p_j/(1-sum_{i<j} p_i)
        yj = torch.binomial(nleft, q, generator=gen)          # nested-binomial multinomial draw
        stat += (yj - e) ** 2 / e
        nleft -= yj
    stat += (nleft - e) ** 2 / e
    n = S
    kth = min(int(np.ceil((1.0 - alpha) * n)) - 1, n - 1)
    thr = float(torch.kthvalue(stat, kth + 1).values)
    _QT_THR_CACHE[key] = thr
    return thr


class QuantTreeCD(Detector):
    """QuantTree (Boracchi et al., ICML 2018) used as a batch change detector.

    A QuantTree histogram with K equiprobable bins is fitted on the first N
    samples of the segment.  Non-overlapping test batches of nu samples are then
    tested with the Pearson statistic sum_j (y_j - nu/K)^2/(nu/K) (y_j = count of
    the batch in bin j); the batch is flagged when the statistic exceeds the
    distribution-free (1-alpha)-quantile of its null law (see
    ``quanttree_pearson_threshold``).  The alarm index is the last sample of the
    flagged batch.

    arl0 -> alpha = nu / arl0 (Sec. 3 of Frittoli et al.: ARL0 = nu/alpha for
    batch monitoring; capped at 0.5).  Defaults: K=32, nu=32 (paper's QuantTree
    configuration), N=1000.
    Reset: after an alarm the next N samples form the new reference; the reference
    histogram is never updated otherwise.
    Deviation: the original is a two-sample test on one batch; the stream
    wrapper (consecutive batches, ARL0 = nu/alpha) is the one used in the QT-EWMA
    paper.  ``alpha`` overrides arl0.
    """
    name = "QuantTree"
    supervised = False
    uses_gpu = True

    def __init__(self, arl0: float = 5000.0, K: int = 32, nu: int = 32, N: int = 1000,
                 alpha: Optional[float] = None, burnin: int = 300, mc_sims: int = 1_000_000):
        if N < burnin:
            raise ValueError("N must be >= burnin")
        self.arl0 = float(arl0)
        self.K, self.nu, self.N = int(K), int(nu), int(N)
        self.alpha = float(alpha) if alpha is not None else min(0.5, self.nu / self.arl0)
        self.burnin = int(burnin)
        self.mc_sims = int(mc_sims)
        self._thr = None

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        X = np.asarray(X) if not isinstance(X, np.ndarray) else X
        T = X.shape[0]
        rng = np.random.default_rng(seed)
        K, nu, N = self.K, self.nu, self.N
        if self._thr is None:
            self._thr = quanttree_pearson_threshold(K, N, nu, self.alpha, self.mc_sims)
        e = nu / K
        alarms = []
        start = 0
        while start + N + nu <= T:
            tree = _QuantTree(K).build(X[start:start + N], rng)
            pos = start + N
            fired = None
            while pos + nu <= T:
                cnt = np.bincount(tree.bins(X[pos:pos + nu]), minlength=K)
                if np.sum((cnt - e) ** 2) / e > self._thr:
                    fired = pos + nu - 1
                    break
                pos += nu
            if fired is None:
                break
            alarms.append(fired)
            start = fired + 1
        return np.asarray(alarms, dtype=np.int64)


# ===========================================================================
# EI-kMeans (TCYB 2021)
# ===========================================================================
class _EIkMeansHist:
    """EI-kMeans histogram, ported from the official EIkMeans_lib.EIkMeans."""
    THETA = np.arange(0.0, 1.0, 0.05)        # the code; the paper text says {0,0.05,...,1.5}

    def __init__(self, k: int, init_mean: bool = False):
        self.k = int(k)
        self.init_mean = init_mean

    @staticmethod
    def _dist(C, Z):
        sq_c = np.einsum("ij,ij->i", C, C)
        sq_z = np.einsum("ij,ij->i", Z, Z)
        D2 = sq_c[:, None] + sq_z[None, :] - 2.0 * (C @ Z.T)
        return np.sqrt(np.maximum(D2, 0.0))

    def _assign(self, C, coe, Z):
        return np.argmin(self._dist(C, Z) * coe[:, None], axis=0)

    @staticmethod
    def _greedy_init(Z, k, Dfull, init_mean):
        """Greedy equal-intensity initialisation (Alg. 1): repeatedly take the point
        whose p_size-th nearest neighbour (self included, as in sklearn's
        kneighbors(temp_data)) is farthest and label its p_size neighbours."""
        m = Z.shape[0]
        p_size = max(int(m / k), 1)
        lab = np.full(m, -1, dtype=np.int64)
        rem = np.arange(m)
        for i in range(k - 1):
            rt = torch.as_tensor(rem, device=Dfull.device)
            sub = Dfull[rt][:, rt]
            ps = min(p_size, rem.size)
            kd = torch.kthvalue(sub, ps, dim=1).values
            g = int(torch.argmax(kd))
            nn = torch.topk(sub[g], ps, largest=False).indices.cpu().numpy()
            lab[rem[nn]] = i
            rem = np.delete(rem, nn)
        lab[lab == -1] = k - 1
        if init_mean:
            return np.stack([Z[lab == i].mean(axis=0) for i in range(k)])
        # official code: the first member of each group is the initial centre
        return np.stack([Z[np.where(lab == i)[0][0]] for i in range(k)])

    def build(self, Z_train: np.ndarray, test_size: int, ini_size: int = 2000):
        from sklearn.cluster import KMeans
        m = Z_train.shape[0]
        Zi = Z_train[:ini_size] if m > ini_size else Z_train
        mi = Zi.shape[0]
        k_max = int(min(test_size / 5.0, m / 50.0))
        self.k = max(2, min(k_max, self.k))
        Zg = gpu.to_dev(Zi)
        Dfull = torch.cdist(Zg, Zg)                         # distance matrix of the initialisation set
        min_num = 50
        k = self.k + 1
        uc = np.array([0])
        C = None
        coe = None
        while np.min(uc) < min_num:
            k -= 1
            if k == 1:                                      # protection branch of the code
                init = self._greedy_init(Zi, self.k, Dfull, self.init_mean)
                km = KMeans(n_clusters=self.k, n_init=1, init=init, random_state=0).fit(Zi)
                C = km.cluster_centers_
                coe = np.ones(self.k)
                break
            init = self._greedy_init(Zi, k, Dfull, self.init_mean)
            km = KMeans(n_clusters=k, n_init=1, init=init, random_state=0).fit(Zi)
            C = km.cluster_centers_
            labs, cnt = np.unique(km.labels_, return_counts=True)
            uc = cnt
            dr = uc / (mi / k)
            for th in self.THETA:
                if dr.shape[0] < k:
                    break
                coe = np.exp((dr - 1.0) * th)
                lab = self._assign(C, coe, Zi)
                uc = np.bincount(lab, minlength=k).astype(float)
                dr = uc / int(mi / k)
                if np.min(uc) > min_num:
                    break
        self.C, self.coe = C, coe
        lab = self._assign(C, coe, Z_train)
        self.lambdas = np.bincount(lab, minlength=C.shape[0]).astype(float)
        return self

    def test_p(self, Zt: np.ndarray) -> float:
        from scipy.stats import chi2_contingency
        lab = self._assign(self.C, self.coe, Zt)
        obs = np.bincount(lab, minlength=self.C.shape[0]).astype(float)
        tab = np.stack([self.lambdas, obs])
        keep = tab.sum(axis=0) > 0
        tab = tab[:, keep]
        if tab.shape[1] < 2:
            return 1.0
        return float(chi2_contingency(tab)[1])


class EIkMeans(Detector):
    """EI-kMeans drift detector (Liu, Lu, Zhang, IEEE T-Cyb 2021), stream wrapper.

    Algorithm.  On the reference set (N samples) an equal-intensity k-means
    histogram is built: greedy equal-intensity initialisation (Alg. 1), k-means,
    amplify-shrink of the cluster distances with coefficients exp(theta (r_k-1))
    searched over theta in {0,0.05,...,0.95} until every cell holds more than 50
    points, otherwise k := k-1 (Alg. 2); k is capped by min(k, W/5, N/50).  Every
    test window of W consecutive samples is assigned to the cells and compared
    with the reference counts by Pearson's chi-square test of homogeneity on the
    2 x k contingency table (Alg. 3, scipy.stats.chi2_contingency); the window is
    flagged when p < alpha.  Alarm index = last sample of the window.

    Parameters
    ----------
    arl0 : the paper uses a fixed alpha = 0.05.  To share ARL0 targets, alpha =
        min(0.5, W/arl0) (one test per window => ARL0 ~ W/alpha); ``alpha`` overrides.
        The chi-square test is only asymptotically exact, and windows are
        treated as independent.
    k : maximum number of cells (official demo: 25).
    W : test window size (paper: 200-250).  N : reference size (paper: 2000-5000;
        here default 1000, the stream's reference convention).
    pca_dim : if the feature dimension exceeds pca_dim the standardised data are
        projected on the top pca_dim principal axes of the reference set before
        clustering (deviation: not part of the paper, which says pre-processing
        such as dimensionality reduction is out of scope; needed for d=3600).
    init_mean : False = official code (first member of each greedy group seeds
        k-means), True = paper text (group mean).
    Reset: after an alarm at t the next N samples (t+1..t+N) are the new
    reference (standardisation, PCA, histogram refitted); testing resumes at t+N+1.
    Deviations: no theta up to 1.5 (code uses < 1.0); empty cells (zero in both
    rows) are dropped before the test; chi-square window tests, no sequential
    correction.
    """
    name = "EI-kMeans"
    supervised = False
    uses_gpu = True

    def __init__(self, arl0: float = 5000.0, k: int = 25, W: int = 200, N: int = 1000,
                 alpha: Optional[float] = None, burnin: int = 300, pca_dim: int = 50,
                 init_mean: bool = False):
        if N < burnin:
            raise ValueError("N must be >= burnin")
        self.arl0 = float(arl0)
        self.k, self.W, self.N = int(k), int(W), int(N)
        self.alpha = float(alpha) if alpha is not None else min(0.5, self.W / self.arl0)
        self.burnin = int(burnin)
        self.pca_dim = int(pca_dim)
        self.init_mean = bool(init_mean)

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        from threadpoolctl import threadpool_limits
        X = np.asarray(X) if not isinstance(X, np.ndarray) else X
        T, d = X.shape
        N, W = self.N, self.W
        alarms = []
        start = 0
        with threadpool_limits(limits=1):
            while start + N + W <= T:
                mu, sd = _fit_std(X[start:start + self.burnin])
                Ztr = (np.asarray(X[start:start + N], dtype=np.float64) - mu) / sd
                P = None
                if d > self.pca_dim:
                    c = Ztr.mean(axis=0)
                    _, _, Vt = torch.linalg.svd(gpu.to_dev(Ztr - c), full_matrices=False)
                    P = Vt[:self.pca_dim].T.cpu().numpy()
                    Ztr = (Ztr - c) @ P
                hist = _EIkMeansHist(self.k, self.init_mean).build(Ztr, W)
                pos = start + N
                fired = None
                while pos + W <= T:
                    Zt = (np.asarray(X[pos:pos + W], dtype=np.float64) - mu) / sd
                    if P is not None:
                        Zt = (Zt - c) @ P
                    if hist.test_p(Zt) < self.alpha:
                        fired = pos + W - 1
                        break
                    pos += W
                if fired is None:
                    break
                alarms.append(fired)
                start = fired + 1
        return np.asarray(alarms, dtype=np.int64)
