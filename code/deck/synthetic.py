"""Synthetic streams with controlled temporal dependence and drift."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np


def ar1_stream(T: int, D: int, phi: float, rng: np.random.Generator,
               df: Optional[float] = None) -> np.ndarray:
    """Stationary VAR(1) with diagonal coefficient phi and unit marginal
    variance:  x_t = phi x_{t-1} + sqrt(1-phi^2) e_t.  With ``df`` the
    innovations are Student-t (scaled to unit variance)."""
    s = np.sqrt(max(1.0 - phi ** 2, 1e-12))
    if df is None:
        E = rng.standard_normal((T, D))
    else:
        E = rng.standard_t(df, size=(T, D)) * np.sqrt((df - 2.0) / df)
    X = np.empty((T, D))
    X[0] = rng.standard_normal(D)
    for t in range(1, T):
        X[t] = phi * X[t - 1] + s * E[t]
    return X


def ma_stream(T: int, D: int, q: int, rng: np.random.Generator) -> np.ndarray:
    """q-dependent moving-average stream with equal weights, unit variance."""
    E = rng.standard_normal((T + q, D))
    w = np.ones(q + 1) / np.sqrt(q + 1)
    X = np.zeros((T, D))
    for j in range(q + 1):
        X += w[j] * E[q - j:q - j + T]
    return X


def apply_drift(X: np.ndarray, t0: int, kind: str, magnitude: float,
                rng: np.random.Generator, rank: int = 3,
                frac: float = 0.25, t1: Optional[int] = None) -> np.ndarray:
    """Apply a drift from index t0 onwards (ramp until t1 for gradual).

    kind:
      'mean_iso'  : shift of norm magnitude*sqrt(D) along a random direction
      'mean_sub'  : shift of norm ``magnitude`` (in s.d. units) inside a random
                    ``rank``-dimensional subspace
      'scale'     : covariance-only change: a random ``frac`` of the features
                    is scaled by (1 + magnitude) around its mean
      'corr'      : covariance-only change: a random rotation mixing pairs of
                    features (marginal variances kept)
    """
    X = X.copy()
    T, D = X.shape
    w = np.zeros(T)
    if t1 is None:
        w[t0:] = 1.0
    else:
        w[t0:t1] = np.linspace(0.0, 1.0, t1 - t0, endpoint=False)
        w[t1:] = 1.0
    w = w[:, None]
    if kind == "mean_iso":
        u = rng.standard_normal(D)
        u /= np.linalg.norm(u)
        X += w * (magnitude * np.sqrt(D)) * u
    elif kind == "mean_sub":
        Q, _ = np.linalg.qr(rng.standard_normal((D, rank)))
        v = Q @ (rng.standard_normal(rank))
        v *= magnitude / np.linalg.norm(v)
        X += w * v
    elif kind == "scale":
        idx = rng.choice(D, size=max(1, int(round(frac * D))), replace=False)
        mu = X[:t0, idx].mean(axis=0) if t0 > 0 else X[:, idx].mean(axis=0)
        X[:, idx] = mu + (X[:, idx] - mu) * (1.0 + magnitude * w)
    elif kind == "corr":
        perm = rng.permutation(D)
        th = magnitude * np.pi / 4.0
        c, s = np.cos(th), np.sin(th)
        Y = X.copy()
        for a, bb in zip(perm[0::2], perm[1::2]):
            xa, xb = X[:, a], X[:, bb]
            # rotate pair -> induces correlation, keeps unit variance if equal
            ya = c * xa + s * xb
            yb = s * xa + c * xb
            nrm = np.sqrt(c * c + s * s)
            Y[:, a] = (1 - w[:, 0]) * xa + w[:, 0] * ya / nrm
            Y[:, bb] = (1 - w[:, 0]) * xb + w[:, 0] * yb / nrm
        X = Y
    else:
        raise ValueError(kind)
    return X


def ar_multi_drift(T: int, D: int, phi: float, kind: str, drifts, mag: float,
                   rng: np.random.Generator, r: int = 3) -> np.ndarray:
    """AR(1) stream with several change points.

    kind='null' : no change.
    kind='mean' : at each change point the mean moves by ``mag`` (s.d. units,
                  Euclidean norm) inside a fresh random r-dimensional subspace
                  (shifts accumulate).
    kind='cov'  : covariance-only change: at each change point the s.d. along
                  r fresh random orthonormal axes is multiplied by ``mag``
                  (the previous axes return to unit s.d.).
    """
    X = ar1_stream(T, D, phi, rng)
    if kind == "null" or not len(drifts):
        return X
    bounds = list(drifts) + [T]
    shift = np.zeros(D)
    for j, t0 in enumerate(drifts):
        t1 = bounds[j + 1]
        Q, _ = np.linalg.qr(rng.standard_normal((D, r)))
        if kind == "mean":
            v = Q @ rng.standard_normal(r)
            shift = shift + mag * v / np.linalg.norm(v)
            X[t0:t1] += shift
        elif kind == "cov":
            P = X[t0:t1] @ Q
            X[t0:t1] += (mag - 1.0) * P @ Q.T
        else:
            raise ValueError(kind)
    return X
