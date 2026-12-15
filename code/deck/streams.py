"""Data streams for the experiments.

* USP DS streams (Souza et al., 2020): loaders with a .npz cache.
* A semi-synthetic multi-drift generator that resamples a real data set with
  a "sticky" Markov chain (native temporal adjacency is kept inside runs) and
  switches between concepts at known change points.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.environ.get(
    "DECK_DATA_ROOT",
    "data/USP_DS_Repository")
CACHE = os.environ.get(
    "DECK_CACHE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache"))

USP_FILES = {
    "Asfault": "New datasets/Asfault.csv",
    "Cancer": "New datasets/Cancer.csv",
    "HeartBeats": "New datasets/HeartBeats.csv",
    "MIRS": "New datasets/MIRS.csv",
    "Posture": "New datasets/Posture.csv",
    "SmartMeter": "New datasets/SmartMeter_LADPU.csv",
    "StarLightCurves": "New datasets/StarLightCurves.csv",
    "Twitter": "New datasets/Twitter-USelection.csv",
    # held-out tuning streams (never used in the reported comparisons)
    "UWave": "New datasets/UWave.csv",
    "Yoga": "New datasets/Yoga.csv",
}
USP_MAIN = ["Asfault", "Cancer", "HeartBeats", "MIRS", "Posture",
            "SmartMeter", "StarLightCurves", "Twitter"]
USP_HELDOUT = ["UWave", "Yoga"]




def _read_csv(path: str, label_last: bool = True):
    import pandas as pd
    # Asfault, Posture and SmartMeter each contain one malformed row (two
    # records merged on one line); it is skipped, as in the USP loaders.
    df = pd.read_csv(path, header=None, low_memory=False, on_bad_lines="skip")
    return df


def load_usp(name: str) -> Tuple[np.ndarray, np.ndarray]:
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"usp_{name}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    df = _read_csv(os.path.join(ROOT, USP_FILES[name]))
    if name == "Twitter":
        # column 0 = date, 1-3 = hour/min/sec, 4.. = 2,000-d text embedding;
        # the stream carries no class label: classes are k-means clusters.
        X = df.iloc[:, 4:].to_numpy(dtype=np.float32)
        from sklearn.cluster import KMeans
        y = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X).astype(np.int64)
    else:
        X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
        lab = df.iloc[:, -1].astype(str).to_numpy()
        _, y = np.unique(lab, return_inverse=True)
        y = y.astype(np.int64)
    bad = ~np.isfinite(X)
    if bad.any():
        med = np.nanmedian(np.where(bad, np.nan, X), axis=0)
        X[bad] = np.take(med, np.nonzero(bad)[1])
    np.savez(cp, X=X, y=y)
    return X, y


# Confirmation benchmark: eight UCR archive datasets (timeseriesclassification.com) that no tuning
# stage, design check or earlier test run of this work has read.  The list was fixed before any
# detector ran on them.  Each file holds one series per row with the class label in column 0.
UCR_ROOT = os.environ.get(
    "DECK_UCR_ROOT",
    "data/UCR_confirmation")
UCR_CONF = ["ElectricDevices", "Crop", "FordA", "Wafer", "ECG5000", "TwoPatterns",
            "ChlorineConcentration", "NonInvasiveFetalECGThorax1"]


def load_ucr(name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Train and test split of a UCR dataset, concatenated in the archive order."""
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"ucr_{name}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    Z = np.vstack([np.loadtxt(os.path.join(UCR_ROOT, f"{name}_{part}.txt")) for part in ("TRAIN", "TEST")])
    X = Z[:, 1:].astype(np.float32)
    _, y = np.unique(Z[:, 0], return_inverse=True)
    y = y.astype(np.int64)
    np.savez(cp, X=X, y=y)
    return X, y


# ---------------------------------------------------------------------------
# Semi-synthetic multi-drift generator
# ---------------------------------------------------------------------------
@dataclass
class Concept:
    w: np.ndarray                      # class weights
    shift: np.ndarray                  # additive mean shift (standardised units)
    scale_axes: Optional[np.ndarray] = None   # (D, r) orthonormal axes
    scale: float = 1.0                 # s.d. multiplier along scale_axes


@dataclass
class SemiSyntheticStream:
    X: np.ndarray
    y: np.ndarray
    drifts: List[int]
    kinds: List[str]
    meta: Dict = field(default_factory=dict)


def _principal_axes(Xs: np.ndarray, k: int = 10, rng=None, max_rows: int = 5000):
    idx = np.arange(Xs.shape[0])
    if Xs.shape[0] > max_rows:
        idx = rng.choice(Xs.shape[0], max_rows, replace=False)
    A = Xs[idx] - Xs[idx].mean(0)
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    sd = S / np.sqrt(len(idx) - 1)
    return Vt[:k].T, sd[:k]


def random_change_points(T: int, rng: np.random.Generator, first=(3000, 4000), gap=(2000, 4000),
                         end_margin: int = 1500) -> List[int]:
    """Change points with random spacing: the first uniform on ``first``, then i.i.d. gaps
    uniform on ``gap`` (integers, both ends included); none later than T - end_margin, so the
    detection window of the last change fits in the stream.  Random spacing keeps a detector
    whose restart cycle is fixed from locking onto the change times (with a fixed spacing a
    data-blind alarm clock of the right period reaches F1 = 1)."""
    d: List[int] = []
    t = int(rng.integers(first[0], first[1] + 1))
    while t < T - end_margin:
        d.append(t)
        t += int(rng.integers(gap[0], gap[1] + 1))
    return d


def make_semisynthetic(X: np.ndarray, y: np.ndarray, T: int, kind: str,
                       psi: float, seed: int, spacing: int = 3000,
                       first: Optional[int] = None, ramp: int = 1000,
                       gap_range: Optional[Tuple[int, int]] = (2000, 4000),
                       first_range: Tuple[int, int] = (3000, 4000),
                       pos_seed: Optional[Sequence[int]] = None,
                       mean_mag: float = 1.0, scale_mag: float = 2.0,
                       prior_tv: float = 0.3, r: int = 3) -> SemiSyntheticStream:
    """Resample (X, y) into a stream of length T with drifts at random spacing
    (first change uniform on ``first_range``, then gaps uniform on ``gap_range``);
    ``gap_range=None`` restores the fixed spacing of an earlier version.  ``pos_seed`` seeds the
    change times alone; give every stream realization its own, so that no tuning can learn the times.

    kind: 'prior' (class-prior shift: real covariate shift), 'mean' (mean
    shift of ``mean_mag`` s.d. along r random leading principal axes), 'cov'
    (covariance-only: s.d. along r random leading axes multiplied by
    ``scale_mag``), 'gradual' (the three kinds in turn, each with a linear
    mixing ramp of length ``ramp``).
    psi: probability of continuing with the next row of the same class in the
    original order (native adjacency); 1 - psi: jump to a random row of a
    class drawn from the current concept's weights.  The class process is a
    Markov chain whose stationary law is the concept's weight vector, so the
    stream is stationary between change points.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Xs = (X - mu) / sd
    K = int(y.max()) + 1
    cls_rows = [np.nonzero(y == c)[0] for c in range(K)]
    present = np.array([len(r_) > 0 for r_ in cls_rows])
    w0 = np.array([len(r_) for r_ in cls_rows], dtype=float)
    w0 /= w0.sum()
    axes, ax_sd = _principal_axes(Xs, k=min(10, Xs.shape[1]), rng=rng)
    D = Xs.shape[1]

    if gap_range is None:
        first = spacing if first is None else first
        drifts = list(range(first, T - spacing // 2, spacing))
    else:   # own generator, so the change times do not shift the other random draws
        ps = [int(v) for v in pos_seed] if pos_seed is not None else [int(seed), 2027]
        drifts = random_change_points(T, np.random.default_rng(ps), first_range,
                                      gap_range, end_margin=spacing // 2)
    kinds = []
    concepts = [Concept(w=w0.copy(), shift=np.zeros(D))]
    for j, _ in enumerate(drifts):
        kk = kind if kind != "gradual" else ["prior", "mean", "cov"][j % 3]
        kinds.append(kk)
        prev = concepts[-1]
        c = Concept(w=prev.w.copy(), shift=prev.shift.copy(),
                    scale_axes=prev.scale_axes, scale=prev.scale)
        if kk == "prior":
            for _ in range(1000):
                w = rng.dirichlet(np.ones(K))
                w[~present] = 0
                w /= w.sum()
                if 0.5 * np.abs(w - prev.w).sum() >= prior_tv:
                    break
            c.w = w
        elif kk == "mean":
            sel = rng.choice(axes.shape[1], size=min(r, axes.shape[1]), replace=False)
            sgn = rng.choice([-1.0, 1.0], size=len(sel))
            c.shift = prev.shift + (axes[:, sel] * (sgn * ax_sd[sel])).sum(1) * mean_mag
        elif kk == "cov":
            sel = rng.choice(axes.shape[1], size=min(r, axes.shape[1]), replace=False)
            c.scale_axes = axes[:, sel]     # fresh axes: old axes return to normal
            c.scale = scale_mag
        concepts.append(c)

    # concept index (and mixing prob for gradual ramps) per time step
    cid = np.zeros(T, dtype=np.int64)
    pmix = np.zeros(T)
    for j, t0 in enumerate(drifts):
        cid[t0:] = j + 1
        if kind == "gradual":
            t1 = min(t0 + ramp, T)
            pmix[t0:t1] = np.linspace(0, 1, t1 - t0, endpoint=False)
            pmix[t1:] = 0.0
    # pointers for "next row of the same class"
    ptr = [int(rng.integers(len(r_))) if len(r_) else 0 for r_ in cls_rows]
    Xo = np.empty((T, D))
    yo = np.empty(T, dtype=np.int64)
    cur_c = int(rng.choice(K, p=concepts[0].w))
    for t in range(T):
        k = cid[t]
        if kind == "gradual" and 0 < pmix[t] < 1 and rng.random() >= pmix[t]:
            k = k - 1              # still in the old concept during the ramp
        con = concepts[k]
        if rng.random() < psi and con.w[cur_c] > 0:
            ptr[cur_c] = (ptr[cur_c] + 1) % len(cls_rows[cur_c])
        else:
            cur_c = int(rng.choice(K, p=con.w))
            ptr[cur_c] = int(rng.integers(len(cls_rows[cur_c])))
        row = cls_rows[cur_c][ptr[cur_c]]
        x = Xs[row]
        if con.scale_axes is not None and con.scale != 1.0:
            proj = con.scale_axes.T @ x
            x = x + con.scale_axes @ ((con.scale - 1.0) * proj)
        Xo[t] = x + con.shift
        yo[t] = cur_c
    Xo = Xo * sd + mu
    return SemiSyntheticStream(X=Xo.astype(np.float32), y=yo, drifts=drifts, kinds=kinds,
                               meta={"psi": psi, "kind": kind, "seed": seed, "T": T})


def stream_length(n_orig: int, lo: int = 12000, hi: int = 60000) -> int:
    return int(min(max(n_orig, lo), hi))


# ---------------------------------------------------------------------------
# Native-order real streams with strong autocorrelation
# ---------------------------------------------------------------------------
OLD_FILES = {"Electricity": "Old datasets/Electricity.csv", "NOAA": "Old datasets/NOAA.csv",
             "Rialto": "Old datasets/Rialto.csv", "GasSensor": "Old datasets/GasSensorArray.csv"}
NATIVE = ["Asfault", "HeartBeats", "Electricity", "NOAA", "Rialto", "GasSensor"]


def load_old(name: str) -> Tuple[np.ndarray, np.ndarray]:
    import pandas as pd
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"old_{name}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    df = pd.read_csv(os.path.join(ROOT, OLD_FILES[name]), header=None,
                     on_bad_lines="skip", low_memory=False)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    keep = np.isfinite(X).all(0)
    X = X[:, keep].astype(np.float32)
    _, y = np.unique(df.iloc[:, -1].astype(str).to_numpy(), return_inverse=True)
    np.savez(cp, X=X, y=y.astype(np.int64))
    return X, y.astype(np.int64)


def load_native(name: str):
    if name in OLD_FILES:
        return load_old(name)
    return load_usp(name)


def inject_native(X: np.ndarray, spacing: int, seed: int, first: Optional[int] = None,
                  mean_mag: float = 1.0, scale_mag: float = 2.0, r: int = 3,
                  gap_range: Optional[Tuple[int, int]] = None,
                  first_range: Optional[Tuple[int, int]] = None,
                  pos_seed: Optional[Sequence[int]] = None):
    """Keep the native order (and its autocorrelation) and add sustained
    drifts (every ``spacing`` samples, or at random spacing with ``gap_range``), alternating a mean shift of
    ``mean_mag`` s.d. along r random leading principal axes (cumulative) and
    a covariance-only change (s.d. x ``scale_mag`` along r fresh axes)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    T, D = X.shape
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Xs = (X - mu) / sd
    axes, ax_sd = _principal_axes(Xs, k=min(10, D), rng=rng)
    if gap_range is None:
        first = spacing if first is None else first
        drifts = list(range(first, T - spacing // 2, spacing))
    else:   # random spacing (see random_change_points)
        ps = [int(v) for v in pos_seed] if pos_seed is not None else [int(seed), 2027]
        drifts = random_change_points(T, np.random.default_rng(ps),
                                      first_range or (spacing, spacing + 1000), gap_range,
                                      end_margin=spacing // 2)
    bounds = drifts + [T]
    shift = np.zeros(D)
    kinds = []
    for j, t0 in enumerate(drifts):
        t1 = bounds[j + 1]
        sel = rng.choice(axes.shape[1], size=min(r, axes.shape[1]), replace=False)
        if j % 2 == 0:
            sgn = rng.choice([-1.0, 1.0], size=len(sel))
            shift = shift + (axes[:, sel] * (sgn * ax_sd[sel])).sum(1) * mean_mag
            kinds.append("mean")
        else:
            A = axes[:, sel]
            seg = Xs[t0:t1] - Xs[t0:t1].mean(0)
            Xs[t0:t1] += (scale_mag - 1.0) * (seg @ A) @ A.T
            kinds.append("cov")
        Xs[t0:t1] += shift
    return (Xs * sd + mu).astype(np.float32), drifts, kinds
