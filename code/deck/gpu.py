"""GPU back end (PyTorch, CUDA) for the kernel computations of DECK and Raw-MMD.

CUDA is required: importing a detector and calling ``device()`` without a visible
CUDA GPU stops with an error.  ``DECK_DEVICE=cpu`` selects the NumPy reference
path explicitly; it exists for the CPU/GPU equivalence check
(tests/test_gpu_equivalence.py) and is never chosen automatically.

All kernel arithmetic stays in float64 on the GPU, so a GPU run reproduces the
CPU run up to the order of floating-point summation.  Parts kept on the CPU:
the permutation index arrays (at most 200 x 1,440 integers per batch, drawn with
the detector's NumPy generator so that both paths see identical permutations),
the per-test bookkeeping of the sequential p-value and the alarm list.
"""
from __future__ import annotations

import os

import numpy as np
import torch

_DEVICE = None


def device():
    """The CUDA device of the kernel detectors, or None when DECK_DEVICE=cpu was set."""
    global _DEVICE
    if _DEVICE is not None:
        return None if _DEVICE == "cpu" else _DEVICE
    want = os.environ.get("DECK_DEVICE", "cuda").lower()
    if want == "cpu":
        _DEVICE = "cpu"
        return None
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (gpu-compute rule); check the driver and the .venv torch build")
    _DEVICE = torch.device(want)
    # TF32 affects float32 products only; the kernel path below is float64
    torch.backends.cuda.matmul.allow_tf32 = True
    return _DEVICE


def run_info() -> dict:
    """Device and software versions recorded with every result."""
    d = device()
    return {"device": torch.cuda.get_device_name(d) if d is not None else "cpu (DECK_DEVICE=cpu)",
            "torch": torch.__version__, "cuda": torch.version.cuda}


def to_dev(a: np.ndarray):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device())


def sq_dists_t(Z):
    """Pairwise squared distances of the rows of a float64 tensor (diagonal zero)."""
    sq = (Z * Z).sum(dim=1)
    D = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    D.clamp_(min=0.0)
    D.fill_diagonal_(0.0)
    return D


def cross_sq_dists_t(A, B):
    """Squared distances between the rows of A and the rows of B."""
    D = (A * A).sum(dim=1)[:, None] + (B * B).sum(dim=1)[None, :] - 2.0 * (A @ B.T)
    return D.clamp_(min=0.0)


def median_offdiag_t(D) -> float:
    """Median of the positive upper-triangular entries (same rule as base.median_sq_dist)."""
    n = D.shape[0]
    iu = torch.triu_indices(n, n, offset=1, device=D.device)
    v = D[iu[0], iu[1]]
    v = v[v > 0]
    if v.numel() == 0:
        return 1.0
    s, _ = torch.sort(v)
    k = s.numel()
    if k % 2:
        return float(s[k // 2])
    return float(0.5 * (s[k // 2 - 1] + s[k // 2]))


class TorchBlockPerm:
    """GPU version of BlockPermMMDTest.pvalue: same statistic, same permutations."""

    def __init__(self, test):
        self.t = test

    def kernel_blocks(self, D2, k: int, extra=None):
        bk = self.t.b - self.t.gap
        med = median_offdiag_t(D2)
        kers = [torch.exp(-D2 / (c * med)) for c in self.t.bw_mults]
        kers += [to_dev(e) if isinstance(e, np.ndarray) else e for e in (extra or [])]
        Ms = []
        for K in kers:
            K = K.clone() if K.data_ptr() == D2.data_ptr() else K
            K.fill_diagonal_(0.0)
            Ms.append(K if bk == 1 else K.reshape(k, bk, k, bk).sum(dim=(1, 3)))
        Ms = torch.stack(Ms)                      # (L,k,k)
        r = Ms.sum(dim=2)                         # (L,k)
        tot = r.sum(dim=1)                        # (L,)
        return Ms, r, tot

    @staticmethod
    def _stats(Ms, r, tot, idx: np.ndarray, k: int, n_eff: float, m_eff: float):
        """Unbiased MMD^2 of every selection (rows of idx), shape (L,P)."""
        P = idx.shape[0]
        X = torch.zeros((P, k), dtype=torch.float64, device=Ms.device)
        X.scatter_(1, torch.as_tensor(idx, dtype=torch.long, device=Ms.device), 1.0)
        S_cc = (torch.matmul(X, Ms) * X).sum(dim=2)    # (L,P)
        sr = r @ X.T                                   # (L,P)
        S_cr = sr - S_cc
        S_rr = tot[:, None] - 2.0 * sr + S_cc
        return (S_rr / (n_eff * (n_eff - 1.0)) + S_cc / (m_eff * (m_eff - 1.0))
                - 2.0 * S_cr / (n_eff * m_eff))

    def pvalue(self, D2, kR: int, kC: int, rng: np.random.Generator, extra=None):
        t = self.t
        k = kR + kC
        bk = t.b - t.gap
        n_eff, m_eff = float(kR * bk), float(kC * bk)
        Ms, r, tot = self.kernel_blocks(D2, k, extra)

        def draw(P):
            return np.argsort(rng.random((P, k)), axis=1)[:, :kC]

        obs_idx = np.arange(kR, k)[None, :]
        s_obs = self._stats(Ms, r, tot, obs_idx, k, n_eff, m_eff)[:, 0]
        s_pil = self._stats(Ms, r, tot, draw(t.n_pilot), k, n_eff, m_eff)
        mu = s_pil.mean(dim=1)
        sd = s_pil.std(dim=1, unbiased=True)
        sd = torch.where(sd > 1e-12, sd, torch.full_like(sd, 1e-12))
        t_obs = float(torch.max((s_obs - mu) / sd))
        # a permutation equal to the observed split must count as an exceedance; the
        # tolerance absorbs summation-order noise (counting near-ties is conservative)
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
                return {"p": t.h / L, "t": t_obs, "draws": L}
            exceed = int(cum[-1])
            drawn += P
        return {"p": (exceed + 1.0) / (t.p_max + 1.0), "t": t_obs, "draws": drawn}
