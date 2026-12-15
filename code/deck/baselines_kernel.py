"""Kernel / conformal baselines requested by the reviewers.

* WildBootstrapMMD  ("WB-MMD")      Chwialkowski, Sejdinovic, Gretton (NeurIPS 2014)
* ConformalMartingale ("CTM")       Vovk (2021); Volkhonskiy et al. (COPA 2017)
* FoMEDTKDE ("FoMED-TKDE")          the authors' previous method (IEEE TKDE submission)

All three follow the ``deck.base.Detector`` interface.  See
``notes/baselines_kernel.md`` for the equations, defaults and deviations.

GPU port (PyTorch, CUDA, float64)
---------------------------------
``DECK_DEVICE=cpu`` selects the original NumPy path explicitly; otherwise
``deck.gpu.device()`` is used (it stops with an error when CUDA is missing).  The
random draws (bootstrap multipliers, calibration permutations or block starts, the
uniform variates of the conformal p-values, the random projection) come from the
detector's NumPy generators in the original order, so both paths see identical
draws.

* ``WildBootstrapMMD``: burn-in scaling, distance and kernel matrices, the MMD
  statistic, the AR(1) filter and the centring of the bootstrap multipliers (folded into
  one n x n quadratic-form matrix per test, built from a lower-triangular Toeplitz
  matrix instead of ``scipy.signal.lfilter``), the bootstrap quadratic forms (matrix
  products of all multiplier draws with that matrix) and the exceedance count run
  on the GPU.  The multiplier blocks are
  processed in row batches of ``BATCH`` bootstraps.
* ``ConformalMartingale``: the burn-in scaling and the k-nearest-neighbour
  nonconformity scores (distance matrix, ``topk``, square root, mean) run on the
  GPU for chunks of 2000 samples.
* ``FoMEDTKDE``: scaling, random projection, the null calibration (kernel matrix
  and the gathered quadratic forms of all ``K_calib`` permutations or block
  resamples) and the sliding-window MMD of a chunk of consecutive windows (one
  batched product for the within-window kernels, one product for the
  reference-to-sample kernels) run on the GPU.
* Stays on the CPU: the NumPy random generators and their draws, the sequential
  conformal bookkeeping (sorted score list with ``bisect``, p-value history of the
  last 100 values, betting function, martingale recursion, one scalar per sample),
  the alarm lists and the restart
  bookkeeping (threshold comparisons on arrays far below 1e5 numbers).
"""
from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Union

import numpy as np
from scipy.signal import lfilter

from . import gpu
from .base import Detector, sq_dists, median_sq_dist
from .core import DECK, auto_block_length

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _burnin_scaler(X: np.ndarray, nb: int):
    B = X[:nb]
    mu = B.mean(axis=0)
    sd = B.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def _burnin_scaler_t(Xt, nb: int):
    """GPU version of ``_burnin_scaler`` (float64 tensor in, tensors out)."""
    B = Xt[:nb]
    mu = B.mean(dim=0)
    sd = B.std(dim=0, unbiased=False)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    return mu, sd


# ---------------------------------------------------------------------------
# 1. Wild-bootstrap MMD (Chwialkowski et al. 2014)
# ---------------------------------------------------------------------------
class WildBootstrapMMD(Detector):
    """Two-sample MMD test with the wild bootstrap of Chwialkowski et al. (2014),
    run under the DECK monitoring protocol (same burn-in scaling, geometry,
    level alpha = m/(arl0-n), disjoint windows, fresh-reference reset).

    Statistic (V-statistic, diagonal included, Gaussian kernel
    k(u,v)=exp(-||u-v||^2/med), med = median pooled squared distance):
        MMD_V = (1/n^2) sum Kxx + (1/m^2) sum Kyy - (2/(nm)) sum Kxy.
    Bootstrap, unequal sample sizes (paper Eq. (4), Sec. 4.1):
        MMD_b = (1/n^2) W~x' Kxx W~x + (1/m^2) W~y' Kyy W~y - (2/(nm)) W~x' Kxy W~y
    with two INDEPENDENT multiplier processes
        W_t = exp(-1/l) W_{t-1} + sqrt(1-exp(-2/l)) eps_t   (Sec. 2, [19, Rem. 2])
    centred empirically, W~_t = W_t - mean(W)   (Eq. (3)/(4)).
    Reject if MMD_V exceeds the (1-alpha) empirical quantile of the bootstrap
    draws (implemented as p = (1+#{b >= stat})/(B+1) <= alpha).

    l : 'auto' = Politis-White block length of the burn-in (as DECK, floored at
        1) or a fixed number.  n_boot: None -> max(499, ceil(20/alpha)).
    """
    name = "WB-MMD"
    supervised = False
    uses_gpu = True
    BATCH = 2048                    # bootstrap draws per GPU batch (bounds the memory)

    def __init__(self, n0: int = 300, m0: int = 60, arl0: float = 5000.0,
                 alpha: Optional[float] = None, l: Union[str, float] = "auto",
                 n_boot: Optional[int] = None, burnin: Optional[int] = None,
                 grow: int = 0, name: Optional[str] = None):
        self.n0, self.m0, self.arl0 = int(n0), int(m0), float(arl0)
        self.grow = int(grow)
        self.alpha = alpha
        self.l = l
        self.n_boot = n_boot
        self.burnin = int(burnin) if burnin is not None else int(n0)
        if name is not None:
            self.name = name

    def _multipliers(self, rng, B: int, n: int, l: float) -> np.ndarray:
        a = math.exp(-1.0 / l)
        s = math.sqrt(1.0 - math.exp(-2.0 / l))
        e = rng.standard_normal((B, n))
        e[:, 0] /= s                    # W_0 ~ N(0,1) (stationary start)
        W = lfilter([s], [1.0, -a], e, axis=1)
        return W - W.mean(axis=1, keepdims=True)

    @staticmethod
    def _filter_matrix(n: int, l: float, dev, cache: dict):
        """Matrix F (n x n) with W = e' F^T = lfilter([s], [1, -a], e', axis=1):
        F[i, j] = s a^(i-j) for i >= j, a = exp(-1/l), s = sqrt(1 - exp(-2/l))."""
        key = (n, l)
        F = cache.get(key)
        if F is None:
            s = math.sqrt(1.0 - math.exp(-2.0 / l))
            i = torch.arange(n, dtype=torch.float64, device=dev)
            diff = i[:, None] - i[None, :]
            F = torch.where(diff >= 0, s * torch.exp(-diff.clamp(min=0.0) / l),
                            torch.zeros((), dtype=torch.float64, device=dev))
            cache.clear()
            cache[key] = F
        return F

    def _bootstrap_gpu(self, rng, B: int, nr: int, m: int, l: float, Kxx, Kyy, Kxy, cache):
        """Bootstrap statistics (B,) of Eq. (4).

        The multipliers W = e' F^T (AR(1) filter, F lower-triangular Toeplitz, e' the
        standard normals with the first column divided by s) are centred, Wc = W C
        with C = I - 11'/n, so that every quadratic form is e' Q e'^T with
        Q = F' C K C F (n x n, built once per test).  The normals are drawn by the
        NumPy generator (Wx first, then Wy, the order of the CPU path)."""
        dev = Kxx.device
        s = math.sqrt(1.0 - math.exp(-2.0 / l))
        ex = rng.standard_normal((B, nr))
        ey = rng.standard_normal((B, m))
        Fx = self._filter_matrix(nr, l, dev, cache.setdefault("x", {}))
        Fy = self._filter_matrix(m, l, dev, cache.setdefault("y", {}))
        Ax = Fx - Fx.mean(dim=0, keepdim=True)          # C F
        Ay = Fy - Fy.mean(dim=0, keepdim=True)
        Qx = Ax.T @ (Kxx @ Ax)
        Qy = Ay.T @ (Kyy @ Ay)
        Rm = (Ax.T @ Kxy) @ Ay
        for Q in (Qx, Qy):                              # first column of e' carries 1/s
            Q[0, :] /= s
            Q[:, 0] /= s
        Rm[0, :] /= s
        Rm[:, 0] /= s
        out = torch.empty(B, dtype=torch.float64, device=dev)
        for b0 in range(0, B, self.BATCH):
            b1 = min(B, b0 + self.BATCH)
            Ex = torch.as_tensor(ex[b0:b1], device=dev)
            Ey = torch.as_tensor(ey[b0:b1], device=dev)
            out[b0:b1] = (((Ex @ Qx) * Ex).sum(dim=1) / nr ** 2
                          + ((Ey @ Qy) * Ey).sum(dim=1) / m ** 2
                          - 2.0 * ((Ex @ Rm) * Ey).sum(dim=1) / (nr * m))
        return out

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T = X.shape[0]
        nb = min(self.burnin, T)
        dev = gpu.device()
        if dev is not None:
            Zt = gpu.to_dev(X)
            mu_t, sd_t = _burnin_scaler_t(Zt, nb)
            Zt = (Zt - mu_t) / sd_t
            Z = Zt[:nb].cpu().numpy()          # burn-in only (block length of the multipliers)
        else:
            mu, sd = _burnin_scaler(X, nb)
            Z = (X - mu) / sd
        kR, kC, n, m = DECK(n0=self.n0, m0=self.m0).geometry(1)
        J = max(0, min(self.grow, (kR - kC) // kC))     # growing reference as in DECK
        n1 = n - J * m
        if self.alpha is not None:
            alpha = float(self.alpha)
        elif J == 0:
            alpha = float(min(0.5, m / max(self.arl0 - n, n + m)))
        else:
            alpha = DECK(n0=self.n0, m0=self.m0, arl0=self.arl0).level(n, m, J)
        B = int(self.n_boot) if self.n_boot else max(499, int(math.ceil(20.0 / alpha)))
        if self.l == "auto":
            l = max(1.0, auto_block_length(Z[:nb]))
        else:
            l = max(float(self.l), 1e-3)
        self.l_, self.n_, self.m_, self.alpha_, self.B_ = l, n, m, alpha, B
        fcache: dict = {}
        alarms: List[int] = []
        t = nb
        while t + n1 + m <= T:
            re = t + n1          # end of the reference; it grows by m per test until n
            c = re
            alarmed = False
            while c + m <= T:
                nr = re - t
                if dev is not None:
                    P = torch.cat([Zt[t:re], Zt[c:c + m]], dim=0)
                    D2 = gpu.sq_dists_t(P)
                    K = torch.exp(-D2 / max(gpu.median_offdiag_t(D2), 1e-12))
                    Kxx, Kyy, Kxy = K[:nr, :nr], K[nr:, nr:], K[:nr, nr:]
                    stat = Kxx.sum() / nr ** 2 + Kyy.sum() / m ** 2 - 2.0 * Kxy.sum() / (nr * m)
                    bs = self._bootstrap_gpu(rng, B, nr, m, l, Kxx, Kyy, Kxy, fcache)
                    p = (1.0 + int((bs >= stat).sum())) / (B + 1.0)
                else:
                    R = Z[t:re]
                    C = Z[c:c + m]
                    P = np.vstack([R, C])
                    D2 = sq_dists(P)
                    K = np.exp(-D2 / max(median_sq_dist(D2), 1e-12))
                    Kxx, Kyy, Kxy = K[:nr, :nr], K[nr:, nr:], K[:nr, nr:]
                    stat = Kxx.sum() / nr ** 2 + Kyy.sum() / m ** 2 - 2.0 * Kxy.sum() / (nr * m)
                    Wx = self._multipliers(rng, B, nr, l)
                    Wy = self._multipliers(rng, B, m, l)
                    bs = (np.einsum("bi,bi->b", Wx @ Kxx, Wx) / nr ** 2
                          + np.einsum("bi,bi->b", Wy @ Kyy, Wy) / m ** 2
                          - 2.0 * np.einsum("bi,bi->b", Wx @ Kxy, Wy) / (nr * m))
                    p = (1.0 + np.sum(bs >= stat)) / (B + 1.0)
                if p <= alpha:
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


# ---------------------------------------------------------------------------
# 2. Inductive conformal test martingale (Vovk 2021; Volkhonskiy et al. 2017)
# ---------------------------------------------------------------------------
def _g_mixture(p: float) -> float:
    """Simple-mixture betting function g(p)=int_0^1 eps p^(eps-1) d eps."""
    p = min(max(p, 1e-12), 1.0)
    L = math.log(p)
    if abs(L) < 1e-3:
        return 0.5 - L / 6.0
    return (p * (L - 1.0) + 1.0) / (p * L * L)


class ConformalMartingale(Detector):
    """Inductive conformal martingale change detector (CTM).

    * training set = first ``burnin`` standardised samples after (re)start;
    * nonconformity score alpha(z) = mean distance to the k nearest training
      points (Volkhonskiy et al. Sec. 3.5, kNN NCM, k=7 in their experiments);
    * smoothed p-value: ``p_mode='stream'`` (Volkhonskiy Alg. 1: rank of
      alpha_n among alpha_1..alpha_n, scores of the monitored stream) or
      ``'calib'`` (rank among the leave-one-out training scores, ICP style);
    * betting function ``betting`` in {'plugin','mixture','jumper'};
    * procedure ``procedure`` in {'sr','cusum'} with threshold c = arl0
      (Vovk 2021, Prop. 4.1 / Cor. 4.2: E(tau_1) >= c under exchangeability).
    * reset after alarm: martingale and p-value history cleared, the next
      ``burnin`` samples form the new training set.
    """
    name = "CTM"
    supervised = False
    uses_gpu = True

    def __init__(self, burnin: int = 300, k: int = 7, arl0: float = 5000.0,
                 threshold: Optional[float] = None, betting: str = "plugin",
                 procedure: str = "sr", p_mode: str = "stream",
                 jump: float = 0.01, kde_window: int = 100, kde_bw: float = 0.1,
                 name: Optional[str] = None):
        self.burnin, self.k, self.arl0 = int(burnin), int(k), float(arl0)
        self.threshold = threshold
        self.betting, self.procedure, self.p_mode = betting, procedure, p_mode
        self.jump, self.kde_window, self.kde_bw = float(jump), int(kde_window), float(kde_bw)
        if name is not None:
            self.name = name

    # -- nonconformity ------------------------------------------------------
    def _scores(self, A: np.ndarray, S: np.ndarray, loo: bool = False) -> np.ndarray:
        d2 = (A * A).sum(1)[:, None] + (S * S).sum(1)[None, :] - 2.0 * A @ S.T
        np.maximum(d2, 0.0, out=d2)
        k = min(self.k + (1 if loo else 0), S.shape[0] - 1)
        part = np.sqrt(np.partition(d2, k - 1, axis=1)[:, :k])
        if loo:
            part = np.sort(part, axis=1)[:, 1:]   # drop the self-distance
        return part.mean(axis=1)

    # -- betting ------------------------------------------------------------
    def _bet(self, p: float, hist: List[float], jstate: List[float]) -> float:
        if self.betting == "mixture":
            return _g_mixture(p)
        if self.betting == "jumper":
            J = self.jump
            tot = sum(jstate)
            for i, e in enumerate((-1.0, 0.0, 1.0)):
                jstate[i] = ((1 - J) * jstate[i] + J * tot / 3.0) * (1.0 + e * (p - 0.5))
            new = sum(jstate)
            g = new / tot
            return g
        # plug-in reflected Gaussian KDE of the last L p-values
        q = np.asarray(hist[-self.kde_window:])
        if q.size < 10:
            return 1.0
        h = self.kde_bw
        inv = 1.0 / (h * math.sqrt(2 * math.pi))
        dens = (np.exp(-0.5 * ((p - q) / h) ** 2) + np.exp(-0.5 * ((p + q) / h) ** 2)
                + np.exp(-0.5 * ((p - 2.0 + q) / h) ** 2)).mean() * inv
        return float(max(dens, 1e-3))

    def _scores_t(self, At, St, loo: bool = False) -> np.ndarray:
        """GPU version of ``_scores``: distance matrix, k smallest, square root, mean."""
        d2 = gpu.cross_sq_dists_t(At, St)
        k = min(self.k + (1 if loo else 0), St.shape[0] - 1)
        part = torch.sqrt(torch.topk(d2, k, dim=1, largest=False).values)
        if loo:
            part = torch.sort(part, dim=1).values[:, 1:]       # drop the self-distance
        return part.mean(dim=1).cpu().numpy()

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T = X.shape[0]
        nb = min(self.burnin, T)
        dev = gpu.device()
        if dev is not None:
            Zt = gpu.to_dev(X)
            mu_t, sd_t = _burnin_scaler_t(Zt, nb)
            Zt = (Zt - mu_t) / sd_t
            scores = self._scores_t
            Z = Zt
        else:
            mu, sd = _burnin_scaler(X, nb)
            Z = (X - mu) / sd
            scores = self._scores
        c = float(self.threshold) if self.threshold is not None else self.arl0
        self.c_ = c
        alarms: List[int] = []
        t0 = 0
        CH = 2000
        while t0 + nb < T:
            S = Z[t0:t0 + nb]
            cal = np.sort(scores(S, S, loo=True)) if self.p_mode == "calib" else None
            seen: List[float] = []              # sorted stream scores
            hist: List[float] = []
            jstate = [1.0 / 3] * 3
            R = 0.0
            pos = t0 + nb
            fired = False
            while pos < T and not fired:
                end = min(T, pos + CH)
                sc = scores(Z[pos:end], S)
                for i, a in enumerate(sc):
                    u = rng.random()
                    if cal is not None:
                        gt = len(cal) - bisect.bisect_right(cal, a)
                        eq = bisect.bisect_right(cal, a) - bisect.bisect_left(cal, a)
                        p = (gt + u * (1 + eq)) / (len(cal) + 1.0)
                    else:
                        bisect.insort(seen, a)
                        gt = len(seen) - bisect.bisect_right(seen, a)
                        eq = bisect.bisect_right(seen, a) - bisect.bisect_left(seen, a)
                        p = (gt + u * eq) / len(seen)
                    g = self._bet(p, hist, jstate)
                    hist.append(p)
                    if self.procedure == "cusum":
                        R = g * max(1.0, R)
                    else:
                        R = g * (R + 1.0)
                    if R >= c:
                        alarms.append(pos + i)
                        t0 = pos + i + 1
                        fired = True
                        break
                pos = end
            if not fired:
                break
        return np.asarray(alarms, dtype=np.int64)


# ---------------------------------------------------------------------------
# 3. FoMED as submitted to IEEE TKDE
# ---------------------------------------------------------------------------
class FoMEDTKDE(Detector):
    """Previous FoMED detector (TKDE submission), per-sample stride 1.

    Burn-in standardisation (first ``burnin`` samples) -> Gaussian random
    projection to d -> reference = next n samples -> tau = (1-alpha) quantile
    of ``K_calib`` null draws (unbiased MMD^2 between two disjoint halves of
    size h=min(m, len(ref)//2) of a permutation of the reference; or, with
    ``block=b``, of two moving-block (circular) bootstrap resamples of the
    reference) -> at each sample the last m samples are compared with the FULL
    reference (``code_variant=True``: only the last m reference samples, as in
    the released code).  On alarm the reference := current window, the window
    is emptied and tau is recalibrated.
    """
    name = "FoMED-TKDE"
    supervised = False
    uses_gpu = True
    CHUNK0, CHUNK_MAX = 64, 2048       # windows per GPU batch (doubles while no alarm occurs)

    def __init__(self, d: int = 64, n: int = 80, m: int = 40, alpha: float = 0.05,
                 K_calib: int = 200, burnin: int = 300, block: Optional[int] = None,
                 code_variant: bool = False, name: Optional[str] = None):
        self.d, self.n, self.m, self.alpha, self.K_calib = int(d), int(n), int(m), float(alpha), int(K_calib)
        self.burnin = int(burnin)
        self.block = block
        self.code_variant = bool(code_variant)
        if name is not None:
            self.name = name

    @staticmethod
    def _gamma(ref: np.ndarray) -> float:
        D = sq_dists(ref)
        v = D[D > 0]
        med = float(np.median(v)) if v.size else 1.0
        return 1.0 / (med + 1e-9)

    @staticmethod
    def _mmd_u(K: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> float:
        a, b = len(ia), len(ib)
        Kaa = K[np.ix_(ia, ia)]
        Kbb = K[np.ix_(ib, ib)]
        Kab = K[np.ix_(ia, ib)]
        return float((Kaa.sum() - np.trace(Kaa)) / (a * (a - 1) + 1e-9)
                     + (Kbb.sum() - np.trace(Kbb)) / (b * (b - 1) + 1e-9)
                     - 2.0 * Kab.mean())

    def _calibrate(self, ref: np.ndarray, rng) -> (float, float):
        r = len(ref)
        gamma = self._gamma(ref)
        h = min(self.m, r // 2)
        if h < 2:
            return gamma, float("inf")
        K = np.exp(-gamma * sq_dists(ref))
        Kz = K.copy()
        np.fill_diagonal(Kz, 0.0)
        Kd = K
        P = self.K_calib
        if self.block is None:
            idx = np.argsort(rng.random((P, r)), axis=1)
            A, Bb = idx[:, :h], idx[:, h:2 * h]
            Kaa = Kz[A[:, :, None], A[:, None, :]].sum((1, 2)) / (h * (h - 1))
            Kbb = Kz[Bb[:, :, None], Bb[:, None, :]].sum((1, 2)) / (h * (h - 1))
            Kab = Kd[A[:, :, None], Bb[:, None, :]].mean((1, 2))
        else:
            b = max(1, int(self.block))
            nb_ = int(math.ceil(h / b))

            def draw():
                st = rng.integers(0, r, size=(P, nb_))
                ii = (st[:, :, None] + np.arange(b)[None, None, :]) % r
                return ii.reshape(P, -1)[:, :h]
            A, Bb = draw(), draw()
            # same-source pairs inside one resample are excluded (as the diagonal)
            mA = (A[:, :, None] != A[:, None, :])
            mB = (Bb[:, :, None] != Bb[:, None, :])
            Kaa = (K[A[:, :, None], A[:, None, :]] * mA).sum((1, 2)) / (h * (h - 1))
            Kbb = (K[Bb[:, :, None], Bb[:, None, :]] * mB).sum((1, 2)) / (h * (h - 1))
            Kab = K[A[:, :, None], Bb[:, None, :]].mean((1, 2))
        null = Kaa + Kbb - 2.0 * Kab
        return gamma, float(np.quantile(null, 1.0 - self.alpha))

    # -- GPU path --------------------------------------------------------------
    @staticmethod
    def _gamma_t(ref):
        """1/(median + 1e-9) of the positive pairwise squared distances, a 0-d tensor
        (no host synchronisation: the median is read by gather on the sorted values)."""
        D = gpu.sq_dists_t(ref)
        n = D.shape[0]
        iu = torch.triu_indices(n, n, offset=1, device=D.device)
        v = D[iu[0], iu[1]]
        pos = v > 0
        k = pos.sum()
        s, _ = torch.sort(torch.where(pos, v, torch.full_like(v, float("inf"))))
        lo = ((k - 1) // 2).clamp(min=0).view(1)
        hi = (k // 2).clamp(min=0).view(1)
        mid = 0.5 * (s.gather(0, lo) + s.gather(0, hi))[0]
        med = torch.where(k > 0, mid, torch.ones_like(mid))
        return 1.0 / (med + 1e-9)

    def _calibrate_t(self, ref, rng):
        """(gamma, tau) as 0-d tensors; tau is the (1-alpha) quantile (linear interpolation,
        as numpy) of the K_calib null statistics."""
        r = ref.shape[0]
        gamma = self._gamma_t(ref)
        h = min(self.m, r // 2)
        if h < 2:
            return gamma, torch.full_like(gamma, float("inf"))
        K = torch.exp(-gamma * gpu.sq_dists_t(ref))
        Kz = K.clone()
        Kz.fill_diagonal_(0.0)
        P = self.K_calib
        lng = lambda a: torch.as_tensor(a, dtype=torch.long, device=ref.device)
        if self.block is None:
            idx = lng(np.argsort(rng.random((P, r)), axis=1))      # one host-to-device copy
            A, Bb = idx[:, :h], idx[:, h:2 * h]
            Kaa = Kz[A[:, :, None], A[:, None, :]].sum(dim=(1, 2)) / (h * (h - 1))
            Kbb = Kz[Bb[:, :, None], Bb[:, None, :]].sum(dim=(1, 2)) / (h * (h - 1))
            Kab = K[A[:, :, None], Bb[:, None, :]].mean(dim=(1, 2))
        else:
            b = max(1, int(self.block))
            nb_ = int(math.ceil(h / b))

            def draw():
                st = rng.integers(0, r, size=(P, nb_))
                ii = (st[:, :, None] + np.arange(b)[None, None, :]) % r
                return ii.reshape(P, -1)[:, :h]
            A, Bb = draw(), draw()
            mA = lng(A[:, :, None] != A[:, None, :])
            mB = lng(Bb[:, :, None] != Bb[:, None, :])
            A, Bb = lng(A), lng(Bb)
            Kaa = (K[A[:, :, None], A[:, None, :]] * mA).sum(dim=(1, 2)) / (h * (h - 1))
            Kbb = (K[Bb[:, :, None], Bb[:, None, :]] * mB).sum(dim=(1, 2)) / (h * (h - 1))
            Kab = K[A[:, :, None], Bb[:, None, :]].mean(dim=(1, 2))
        null = Kaa + Kbb - 2.0 * Kab
        return gamma, torch.quantile(null, 1.0 - self.alpha)

    def _window_stats(self, Zt, rr, gamma, kaa, s0: int, s1: int):
        """Unbiased MMD^2 of the reference ``rr`` against the windows Zt[s:s+m], s in [s0, s1)."""
        m = self.m
        n = rr.shape[0]
        rows = Zt[s0:s1 + m - 1]
        Kr = torch.exp(-gamma * gpu.cross_sq_dists_t(rr, rows))        # (n, C+m-1)
        win = Kr.sum(dim=0).unfold(0, m, 1).sum(dim=1)                 # sum of K(ref, window)
        Wc = rows.unfold(0, m, 1).transpose(1, 2)                      # (C, m, d)
        sq = (Wc * Wc).sum(dim=2)
        D = sq[:, :, None] + sq[:, None, :] - 2.0 * torch.bmm(Wc, Wc.transpose(1, 2))
        D.clamp_(min=0.0)
        D.diagonal(dim1=1, dim2=2).zero_()
        Kc = torch.exp(-gamma * D)
        kbb = (Kc.sum(dim=(1, 2)) - m) / (m * (m - 1) + 1e-9)          # diagonal of K is exactly 1
        return kaa + kbb - 2.0 * win / (n * m)

    def _run_gpu(self, X: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Xt = gpu.to_dev(X)
        T, D = X.shape
        nb = min(self.burnin, T)
        mu, sd = _burnin_scaler_t(Xt, nb)
        W = np.random.default_rng(10_000 + seed).standard_normal((D, self.d)) / math.sqrt(self.d)
        Zt = ((Xt - mu) / sd) @ gpu.to_dev(W)
        m = self.m
        alarms: List[int] = []
        t = nb
        while t + self.n <= T:
            ref = Zt[t:t + self.n]
            t += self.n
            while True:
                gamma, tau = self._calibrate_t(ref, rng)
                rr = ref[-m:] if self.code_variant else ref
                nr = rr.shape[0]
                Krr = torch.exp(-gamma * gpu.sq_dists_t(rr))
                kaa = (Krr.sum() - torch.trace(Krr)) / (nr * (nr - 1) + 1e-9)
                lo = t                               # current window empty
                nxt = lo + m                         # first window end that can be tested
                chunk = self.CHUNK0
                alarmed = False
                while nxt <= T:
                    e1 = min(T, nxt + chunk - 1)     # window ends nxt..e1
                    vals = self._window_stats(Zt, rr, gamma, kaa, nxt - m, e1 - m + 1)
                    hit = np.nonzero((vals > tau).cpu().numpy())[0]       # one host sync per chunk
                    if hit.size:
                        te = nxt + int(hit[0])
                        alarms.append(te - 1)
                        ref = Zt[te - m:te].clone()
                        t = te
                        alarmed = True
                        break
                    nxt = e1 + 1
                    chunk = min(chunk * 2, self.CHUNK_MAX)
                if not alarmed:
                    t = T
                    break
            break
        return np.asarray(alarms, dtype=np.int64)

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        if gpu.device() is not None:
            return self._run_gpu(np.asarray(X, dtype=np.float64), seed)
        return self._run_cpu(X, None, seed)

    def _run_cpu(self, X, y=None, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        nb = min(self.burnin, T)
        mu, sd = _burnin_scaler(X, nb)
        W = np.random.default_rng(10_000 + seed).standard_normal((D, self.d)) / math.sqrt(self.d)
        Z = ((X - mu) / sd) @ W
        alarms: List[int] = []
        t = nb
        while t + self.n <= T:
            ref = Z[t:t + self.n]
            t += self.n
            while True:
                gamma, tau = self._calibrate(ref, rng)
                alarmed = False
                lo = t                               # current window empty
                while t < T:
                    t += 1
                    if t - lo < self.m:
                        continue
                    cur = Z[t - self.m:t]
                    rr = ref[-self.m:] if self.code_variant else ref
                    P = np.vstack([rr, cur])
                    K = np.exp(-gamma * sq_dists(P))
                    nr = len(rr)
                    val = self._mmd_u(K, np.arange(nr), np.arange(nr, nr + self.m))
                    if val > tau:
                        alarms.append(t - 1)
                        ref = cur.copy()
                        alarmed = True
                        break
                if not alarmed:
                    break
            break
        return np.asarray(alarms, dtype=np.int64)
