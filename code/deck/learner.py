"""Fast online learner used to produce the prequential error stream for the
supervised (error-rate) detectors and the downstream-accuracy study.

OnlineGNB: Gaussian naive Bayes with per-class Welford updates, numpy only,
O(D K) per sample, so it scales to D = 3,600 features.

CPU part (gpu-compute rule 3): the learner is strictly sequential, one test-then-
train step per sample on a K x D array (well below 10^5 numbers). A GPU kernel
launch per sample would be slower than the numpy update, so this module stays on
the CPU; every detector that feeds it runs on the GPU.
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Tuple
import numpy as np


class OnlineGNB:
    def __init__(self, n_classes: int, dim: int, var_smoothing: float = 1e-3):
        self.K, self.D = int(n_classes), int(dim)
        self.var_smoothing = var_smoothing
        self.reset()

    def reset(self):
        self.cnt = np.zeros(self.K)
        self.mean = np.zeros((self.K, self.D))
        self.m2 = np.zeros((self.K, self.D))
        self.total = 0

    def predict(self, x: np.ndarray) -> int:
        if self.total == 0:
            return 0
        seen = self.cnt > 1
        if not np.any(seen):
            return int(np.argmax(self.cnt))
        var = self.m2 / np.maximum(self.cnt[:, None] - 1.0, 1.0)
        var = var + self.var_smoothing * (var.mean() + 1e-12)
        ll = -0.5 * (np.log(var) + (x[None, :] - self.mean) ** 2 / var).sum(axis=1)
        ll += np.log((self.cnt + 1.0) / (self.total + self.K))
        ll[~seen] = -np.inf
        return int(np.argmax(ll))

    def learn(self, x: np.ndarray, y: int):
        self.cnt[y] += 1
        self.total += 1
        d = x - self.mean[y]
        self.mean[y] += d / self.cnt[y]
        self.m2[y] += d * (x - self.mean[y])


def prequential(X: np.ndarray, y: np.ndarray,
                on_error: Optional[Callable[[int, int], bool]] = None,
                reset_at: Optional[Iterable[int]] = None,
                n_classes: Optional[int] = None,
                scale_from: int = 300) -> Tuple[np.ndarray, List[int]]:
    """Test-then-train loop.

    * ``on_error(t, err)`` (optional) is called with the 0/1 error of sample
      t and returns True to request a reset (an alarm); the learner is then
      reset after learning nothing from sample t.
    * ``reset_at`` (optional) gives fixed reset indices (e.g. detector alarms
      or oracle drift points); the learner is reset right after that index.
    Features are scaled with statistics of the first ``scale_from`` samples.
    Returns the per-sample correctness array and the list of reset indices.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(np.int64)
    K = int(n_classes or (y.max() + 1))
    mu = X[:scale_from].mean(0)
    sd = X[:scale_from].std(0)
    sd[sd < 1e-8] = 1.0
    Xs = (X - mu) / sd
    model = OnlineGNB(K, X.shape[1])
    resets = set(int(r) for r in (reset_at or []))
    correct = np.zeros(len(y), dtype=np.int8)
    done: List[int] = []
    for t in range(len(y)):
        pred = model.predict(Xs[t])
        ok = int(pred == y[t])
        correct[t] = ok
        alarm = False
        if on_error is not None:
            alarm = bool(on_error(t, 1 - ok))
        if alarm or t in resets:
            model.reset()
            done.append(t)
        else:
            model.learn(Xs[t], int(y[t]))
    return correct, done
