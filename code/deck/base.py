"""Common detector interface and shared numerical helpers.

Every detector in this package (proposed and baselines) implements

    det = SomeDetector(**params)
    alarms = det.run(X, y=None, seed=0)      # -> np.ndarray of int alarm indices

* ``X`` is the full stream, shape (T, D), float32/float64, in arrival order.
* ``y`` is the integer label stream (T,), used ONLY by supervised detectors
  (``supervised = True``).  Unsupervised detectors must ignore it.
* The returned array holds the stream index ``t`` (0-based) of the sample at
  which each alarm was raised, sorted ascending, no duplicates.  The detector
  must behave causally: the decision at time t may use X[:t+1] only.
* After an alarm a detector restarts according to its own published reset
  rule (documented in its class docstring).
* ``seed`` controls every random choice (permutations, random features, ...)
  so that runs are reproducible.
* ``name`` is a short display name; ``params()`` returns the hyper-parameters
  actually used (for the paper's parameter table).
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np


class Detector:
    name: str = "Base"
    supervised: bool = False

    def run(self, X: np.ndarray, y: Optional[np.ndarray] = None,
            seed: int = 0) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def params(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()
                if not k.startswith("_") and isinstance(v, (int, float, str, bool, tuple, type(None)))}


class Clock(Detector):
    """Data-blind reference: an alarm every ``period`` samples, whatever the data.
    Its F1 is the score a detector reaches without looking at the stream under the
    event-level protocol (tolerance window, random change spacing)."""
    name = "Clock"

    def __init__(self, period: int = 1500):
        self.period = int(period)

    def run(self, X: np.ndarray, y: Optional[np.ndarray] = None, seed: int = 0) -> np.ndarray:
        return np.arange(self.period, len(X), self.period, dtype=np.int64)


# ---------------------------------------------------------------------------
# Numerical helpers shared by the kernel detectors
# ---------------------------------------------------------------------------
def sq_dists(Z: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances of the rows of Z (N x d)."""
    Z = np.asarray(Z, dtype=np.float64)
    sq = np.einsum("ij,ij->i", Z, Z)
    D = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(D, 0.0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def median_sq_dist(D: np.ndarray) -> float:
    """Median of the off-diagonal entries of a squared-distance matrix."""
    iu = np.triu_indices(D.shape[0], k=1)
    v = D[iu]
    v = v[v > 0]
    return float(np.median(v)) if v.size else 1.0


def standardize_pooled(Z: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-feature standardisation with statistics of the pooled sample.

    Because the mean and standard deviation are symmetric functions of the
    pooled sample, this transformation preserves exchangeability of the
    pooled observations (required for exact permutation tests).
    """
    mu = Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True)
    sd[sd < eps] = 1.0
    return (Z - mu) / sd


def mmd2_unbiased_from_K(K: np.ndarray, n: int) -> float:
    """Unbiased MMD^2 for the pooled kernel matrix K whose first n rows are
    the reference sample and remaining rows the current sample."""
    m = K.shape[0] - n
    Kxx = K[:n, :n]
    Kyy = K[n:, n:]
    Kxy = K[:n, n:]
    sxx = (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
    syy = (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
    return float(sxx + syy - 2.0 * Kxy.mean())
