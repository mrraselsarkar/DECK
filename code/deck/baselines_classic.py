"""Classic drift-detection baselines (river / own STEPD / original DriftLens).

Supervised error-rate detectors (``supervised = True``)
    DDM, EDDM, ADWIN, HDDM-A, HDDM-W, PH (river 0.27) and STEPD (own code
    from Nishida & Yamauchi, Discovery Science 2007).  Every detector is run
    inside the prequential loop of ``deck.learner.prequential`` (OnlineGNB,
    test-then-train).  The 0/1 ERROR of each sample (1 = misclassified, i.e.
    the quantity whose INCREASE signals drift) is fed to the detector.  On an
    alarm BOTH the learner and the detector are reset (a fresh detector
    object is created; the learner is reset by ``prequential``) and the alarm
    index is recorded.

Unsupervised
    KSWIN: river KSWIN on each of the top-5 PCA scores (PCA and per-feature
    scaling fitted on the first 300 samples), alpha = 0.005/5 (Bonferroni),
    any-of-5 alarm, all 5 reset after an alarm.
    DriftLens: ORIGINAL authors' code (vendored, unmodified, in
    ``third_party/driftlens``; the PyPI artefacts install an empty package).

Default parameters are river's library defaults; deviations are explicit
constructor arguments and are listed in ``params()`` and in
notes/baselines_classic.md.

GPU port (PyTorch, CUDA, float64) of the two unsupervised baselines
-------------------------------------------------------------------
``DECK_DEVICE=cpu`` selects the original NumPy path explicitly; otherwise
``deck.gpu.device()`` is used (it stops with an error when CUDA is missing).
The supervised error-rate detectors (river DDM, EDDM, ADWIN, HDDM, PH and STEPD)
are sequential scalar updates and stay on the CPU (their result files carry
``"device": "cpu"``).

* ``KSWINPCA``: the burn-in scaling of the whole stream, the SVD of the burn-in and
  the projection of all samples on the principal axes run on the GPU.  The river
  KSWIN updates (one scalar per sample and component, a Kolmogorov-Smirnov test on
  a 100-sample window) are sequential and stay on the CPU; they dominate the run
  time, so the GPU port gives no speed-up for this detector.  The sign of a
  singular vector may differ between LAPACK and cuSOLVER; the two-sample
  Kolmogorov-Smirnov statistic is invariant to a sign flip, so the alarms do not
  depend on it.
* ``DriftLensDetector``: the authors' package in ``third_party/driftlens`` is not
  edited.  While a run is active the fitted PCA models of the baseline (sklearn
  objects) are wrapped (``_TorchPCA``): a window with at least ``GPU_MIN_NUMBERS``
  = 10^5 entries (rows x features) is projected on the GPU in float64 by the
  sklearn formula ``(E - mean_) @ components_.T``; smaller windows use sklearn's
  own ``transform``.  The mean, covariance and Frechet distance of a projected
  window touch at most 150 x 150 numbers and stay in the package's NumPy/SciPy
  code (``scipy.linalg.sqrtm``), as rule 3 of the gpu-compute skill allows.  An
  earlier version also moved these small terms to the GPU; with one host
  synchronisation and one 150 x 150 eigendecomposition per distance (about 9,000
  per run) it was five to ten times slower than the CPU on a shared GPU, with
  identical alarms.  The wrapping is undone when the run ends.
* Stays on the CPU: the sklearn PCA fits (one per baseline and label, at most a
  few hundred rows), the elementwise scaling of the stream, the OnlineGNB / KMeans label model, the random window
  sampling of the package (NumPy global generator, index arrays and row gathers),
  the Frechet terms of reduced windows, the river updates and the alarm bookkeeping.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import warnings
from collections import deque
from typing import Dict, List, Optional

import numpy as np
from scipy import stats as _sstats

from . import gpu
from .base import Detector
from .learner import prequential, OnlineGNB

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:  # river is an optional dependency of the package as a whole
    import river
    from river import drift as _rdrift
    from river.drift import binary as _rbin
    RIVER_VERSION = river.__version__
except Exception:  # pragma: no cover
    river = None
    RIVER_VERSION = None


# ---------------------------------------------------------------------------
# STEPD (Nishida & Yamauchi 2007)
# ---------------------------------------------------------------------------
class _STEPDCore:
    """Statistical Test of Equal Proportions.

    Keeps the last ``window`` outcomes (r_r correct among n_r = window) and
    the counts for all older outcomes since the last reset (r_o correct among
    n_o).  Statistic (paper, eq. for T with continuity correction)

        p_hat = (r_o + r_r) / (n_o + n_r)
        T = (|r_o/n_o - r_r/n_r| - 0.5 (1/n_o + 1/n_r))
            / sqrt(p_hat (1-p_hat) (1/n_o + 1/n_r)),

    compared with N(0,1).  Drift: recent accuracy lower than older accuracy and
    one-sided p <= alpha_drift; warning: p <= alpha_warning (no action).
    """

    def __init__(self, window: int = 30, alpha_drift: float = 0.003,
                 alpha_warning: float = 0.05):
        self.window = window
        self.alpha_drift = alpha_drift
        self.alpha_warning = alpha_warning
        self.reset()

    def reset(self):
        self.buf = deque()
        self.r_r = 0
        self.r_o = 0
        self.n_o = 0
        self.warning = False
        self.drift = False

    def update(self, err: int) -> bool:
        ok = 1 - int(err)
        self.buf.append(ok)
        self.r_r += ok
        if len(self.buf) > self.window:
            old = self.buf.popleft()
            self.r_r -= old
            self.r_o += old
            self.n_o += 1
        self.warning = self.drift = False
        n_r = len(self.buf)
        # need a full recent window and at least `window` older samples
        if n_r < self.window or self.n_o < self.window:
            return False
        n_o = self.n_o
        p_o, p_r = self.r_o / n_o, self.r_r / n_r
        if p_r >= p_o:
            return False
        ph = (self.r_o + self.r_r) / (n_o + n_r)
        den = math.sqrt(max(ph * (1.0 - ph) * (1.0 / n_o + 1.0 / n_r), 1e-18))
        T = (abs(p_o - p_r) - 0.5 * (1.0 / n_o + 1.0 / n_r)) / den
        p = float(_sstats.norm.sf(T))
        if p <= self.alpha_drift:
            self.drift = True
        elif p <= self.alpha_warning:
            self.warning = True
        return self.drift


# ---------------------------------------------------------------------------
# adapters: every one exposes .update(err)->bool "drift now"
# ---------------------------------------------------------------------------
class _RiverBinary:
    def __init__(self, obj):
        self.o = obj

    def update(self, err):
        self.o.update(bool(err))
        return bool(self.o.drift_detected)


class _RiverReal:
    """ADWIN / PageHinkley on the real-valued 0/1 error.  ``increase_only``
    ignores alarms raised by a DECREASE of the monitored mean (ADWIN is
    two-sided); a decrease happens systematically right after a learner reset
    because the fresh learner improves."""

    def __init__(self, obj, increase_only: bool, kind: str):
        self.o, self.inc, self.kind = obj, increase_only, kind
        self.prev = None

    def update(self, err):
        if self.kind == "adwin":
            before = self.o.estimation
            self.o.update(float(err))
            if not self.o.drift_detected:
                return False
            return (not self.inc) or (self.o.estimation > before)
        self.o.update(float(err))
        return bool(self.o.drift_detected)


class _SupervisedErrorDetector(Detector):
    """Base class: prequential OnlineGNB + error-stream detector.

    Reset rule: alarm at t  ->  learner re-initialised (knows nothing, learns
    nothing from sample t), detector replaced by a fresh instance.
    """
    supervised = True
    name = "?"

    def _make(self):  # -> object with update(err)->bool
        raise NotImplementedError

    def run(self, X, y=None, seed: int = 0) -> np.ndarray:
        if y is None:
            raise ValueError(f"{self.name} is supervised: pass the label stream y")
        state = {"det": self._make()}

        def on_error(t, err):
            if state["det"].update(err):
                state["det"] = self._make()
                return True
            return False

        _, alarms = prequential(X, y, on_error=on_error)
        return np.asarray(sorted(set(alarms)), dtype=np.int64)

    def _cfg(self) -> Dict:
        return {}

    def params(self) -> Dict:
        d = {"library": f"river {RIVER_VERSION}" if self.name != "STEPD" else "own code",
             "learner": "OnlineGNB (var_smoothing=1e-3), scaling from first 300 samples",
             "input_to_detector": "0/1 error (1 = misclassified)",
             "reset": "learner and detector re-initialised at the alarm index"}
        d.update(self._cfg())
        return d


class DDM(_SupervisedErrorDetector):
    name = "DDM"

    def __init__(self, warm_start: int = 30, warning_threshold: float = 2.0,
                 drift_threshold: float = 3.0):
        self.warm_start, self.warning_threshold, self.drift_threshold = (
            warm_start, warning_threshold, drift_threshold)

    def _make(self):
        return _RiverBinary(_rbin.DDM(self.warm_start, self.warning_threshold,
                                      self.drift_threshold))

    def _cfg(self):
        return dict(warm_start=self.warm_start, warning_threshold=self.warning_threshold,
                    drift_threshold=self.drift_threshold)


class EDDM(_SupervisedErrorDetector):
    name = "EDDM"

    def __init__(self, warm_start: int = 30, alpha: float = 0.95, beta: float = 0.9):
        self.warm_start, self.alpha, self.beta = warm_start, alpha, beta

    def _make(self):
        return _RiverBinary(_rbin.EDDM(self.warm_start, self.alpha, self.beta))

    def _cfg(self):
        return dict(warm_start=self.warm_start, alpha=self.alpha, beta=self.beta)


class HDDM_A(_SupervisedErrorDetector):
    name = "HDDM-A"

    def __init__(self, drift_confidence: float = 0.001, warning_confidence: float = 0.005,
                 two_sided_test: bool = False):
        self.drift_confidence, self.warning_confidence, self.two_sided_test = (
            drift_confidence, warning_confidence, two_sided_test)

    def _make(self):
        return _RiverBinary(_rbin.HDDMA(self.drift_confidence, self.warning_confidence,
                                        self.two_sided_test))

    def _cfg(self):
        return dict(drift_confidence=self.drift_confidence,
                    warning_confidence=self.warning_confidence,
                    two_sided_test=self.two_sided_test)


class HDDM_W(_SupervisedErrorDetector):
    name = "HDDM-W"

    def __init__(self, drift_confidence: float = 0.001, warning_confidence: float = 0.005,
                 lambda_val: float = 0.05, two_sided_test: bool = False):
        self.drift_confidence, self.warning_confidence = drift_confidence, warning_confidence
        self.lambda_val, self.two_sided_test = lambda_val, two_sided_test

    def _make(self):
        return _RiverBinary(_rbin.HDDMW(self.drift_confidence, self.warning_confidence,
                                        self.lambda_val, self.two_sided_test))

    def _cfg(self):
        return dict(drift_confidence=self.drift_confidence,
                    warning_confidence=self.warning_confidence,
                    lambda_val=self.lambda_val, two_sided_test=self.two_sided_test)


class ADWIN(_SupervisedErrorDetector):
    """river ADWIN (delta=0.002 default).  ``increase_only=True`` (default)
    discards alarms caused by a decrease of the error mean (see _RiverReal)."""
    name = "ADWIN"

    def __init__(self, delta: float = 0.002, clock: int = 32, max_buckets: int = 5,
                 min_window_length: int = 5, grace_period: int = 10,
                 increase_only: bool = True):
        self.delta, self.clock, self.max_buckets = delta, clock, max_buckets
        self.min_window_length, self.grace_period = min_window_length, grace_period
        self.increase_only = increase_only

    def _make(self):
        return _RiverReal(_rdrift.ADWIN(delta=self.delta, clock=self.clock,
                                        max_buckets=self.max_buckets,
                                        min_window_length=self.min_window_length,
                                        grace_period=self.grace_period),
                          self.increase_only, "adwin")

    def _cfg(self):
        return dict(delta=self.delta, clock=self.clock, max_buckets=self.max_buckets,
                    min_window_length=self.min_window_length, grace_period=self.grace_period,
                    increase_only=self.increase_only)


class PH(_SupervisedErrorDetector):
    """river PageHinkley on the 0/1 error.  DEVIATION from river's default
    mode='both': we use mode='up' (increase of the error only).  With 'both'
    the detector also fires on the error DECREASE that follows every learner
    reset (the fresh learner improves), giving ~1.5 false alarms/1000 samples
    on the prequential error stream; all other parameters are river defaults."""
    name = "PH"

    def __init__(self, min_instances: int = 30, delta: float = 0.005, threshold: float = 50.0,
                 alpha: float = 0.9999, mode: str = "up"):
        self.min_instances, self.delta, self.threshold = min_instances, delta, threshold
        self.alpha, self.mode = alpha, mode

    def _make(self):
        return _RiverReal(_rdrift.PageHinkley(min_instances=self.min_instances, delta=self.delta,
                                              threshold=self.threshold, alpha=self.alpha,
                                              mode=self.mode), False, "ph")

    def _cfg(self):
        return dict(min_instances=self.min_instances, delta=self.delta,
                    threshold=self.threshold, alpha=self.alpha, mode=self.mode)


class STEPD(_SupervisedErrorDetector):
    name = "STEPD"

    def __init__(self, window: int = 30, alpha_drift: float = 0.003,
                 alpha_warning: float = 0.05):
        self.window, self.alpha_drift, self.alpha_warning = window, alpha_drift, alpha_warning

    def _make(self):
        return _STEPDCore(self.window, self.alpha_drift, self.alpha_warning)

    def _cfg(self):
        return dict(window=self.window, alpha_drift=self.alpha_drift,
                    alpha_warning=self.alpha_warning)


SUPERVISED = {"DDM": DDM, "EDDM": EDDM, "ADWIN": ADWIN, "HDDM-A": HDDM_A,
              "HDDM-W": HDDM_W, "PH": PH, "STEPD": STEPD}


# ---------------------------------------------------------------------------
# KSWIN on the top-k principal-component scores
# ---------------------------------------------------------------------------
class KSWINPCA(Detector):
    """river KSWIN (Raab et al. 2020) on each of the top ``n_pc`` PC scores.

    Scaling (mean/std) and PCA (SVD) are fitted on the first ``n0`` = 300
    samples; monitoring starts at index n0.  Alarm if any component fires; each
    component is tested at alpha / n_pc (Bonferroni); after an alarm ALL
    components are reset (fresh river objects, sliding windows emptied).

    GPU: scaling, SVD and projection (``deck.gpu.device()`` unless
    ``DECK_DEVICE=cpu``).  The river KSWIN updates are sequential scalar updates
    and stay on the CPU.
    """
    name = "KSWIN"
    supervised = False
    uses_gpu = True

    def __init__(self, alpha: float = 0.005, window_size: int = 100, stat_size: int = 30,
                 n_pc: int = 5, n0: int = 300):
        self.alpha, self.window_size, self.stat_size = alpha, window_size, stat_size
        self.n_pc, self.n0 = n_pc, n0

    def params(self):
        return dict(library=f"river {RIVER_VERSION}", alpha=self.alpha,
                    alpha_per_component=self.alpha / self.n_pc, window_size=self.window_size,
                    stat_size=self.stat_size, n_pc=self.n_pc, n0=self.n0,
                    reset="all components re-initialised after an alarm")

    def _make(self, seed):
        return [_rdrift.KSWIN(alpha=self.alpha / self.n_pc, window_size=self.window_size,
                              stat_size=self.stat_size, seed=seed * 1000 + j)
                for j in range(self.n_pc)]

    def run(self, X, y=None, seed: int = 0):
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        n0 = min(self.n0, T)
        k = min(self.n_pc, D)
        if gpu.device() is not None:
            Xt = gpu.to_dev(X)
            mu = Xt[:n0].mean(dim=0)
            sd = Xt[:n0].std(dim=0, unbiased=False)
            sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
            Xs = (Xt - mu) / sd
            B = Xs[:n0]
            _, _, Vt = torch.linalg.svd(B - B.mean(dim=0), full_matrices=False)
            Z = (Xs @ Vt[:k].T).cpu().numpy()                 # (T, k) scores
        else:
            mu = X[:n0].mean(0)
            sd = X[:n0].std(0)
            sd[sd < 1e-8] = 1.0
            Xs = (X - mu) / sd
            _, _, Vt = np.linalg.svd(Xs[:n0] - Xs[:n0].mean(0), full_matrices=False)
            Z = Xs @ Vt[:k].T                                 # (T, k) scores
        dets = self._make(seed)[:k]
        alarms: List[int] = []
        for t in range(n0, T):
            fired = False
            for j, d in enumerate(dets):
                d.update(float(Z[t, j]))
                fired = fired or d.drift_detected
            if fired:
                alarms.append(t)
                dets = self._make(seed + 1 + len(alarms))[:k]
        return np.asarray(alarms, dtype=np.int64)


# ---------------------------------------------------------------------------
# DriftLens (original code, vendored)
# ---------------------------------------------------------------------------
_TP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")


def _import_driftlens():
    if _TP not in sys.path:
        sys.path.insert(0, _TP)
    from driftlens.driftlens import DriftLens as _DL  # noqa: E402
    return _DL


@contextlib.contextmanager
def _numpy_seed(seed):
    """The package draws from numpy's GLOBAL RNG: seed it and restore."""
    st = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(st)


GPU_MIN_NUMBERS = 100_000      # windows with fewer entries are projected by sklearn on the CPU


class _TorchPCA:
    """``transform`` of a fitted sklearn PCA: (E - mean_) @ components_.T (no whitening),
    on the GPU when E has at least GPU_MIN_NUMBERS entries, otherwise sklearn's own."""

    def __init__(self, pca):
        self.pca = pca
        self.mean = gpu.to_dev(pca.mean_)
        self.comp = gpu.to_dev(pca.components_)

    def transform(self, E):
        E = np.asarray(E)
        if E.shape[0] == 0:                       # sklearn raises for an empty window
            raise ValueError("Found array with 0 sample(s)")
        if E.size < GPU_MIN_NUMBERS:
            return self.pca.transform(E)
        Et = gpu.to_dev(E)
        return ((Et - self.mean) @ self.comp.T).cpu().numpy()


class _gpu_linalg:
    """Context of a DriftLens run on the GPU: ``wrap_pca`` replaces the sklearn PCA
    models of a fitted baseline by size-routed GPU transforms (``_TorchPCA``).  The
    package's ``get_mean``, ``get_covariance`` and ``frechet_distance`` are not replaced."""

    def __init__(self):
        _import_driftlens()                       # puts third_party on sys.path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wrap_pca(self, dl):
        """Replace the sklearn PCA models of a fitted baseline by GPU transforms."""
        d = dl.baseline.PCA_models_dict
        d["batch"] = _TorchPCA(d["batch"])
        for k in list(d["per-label"]):
            d["per-label"][k] = _TorchPCA(d["per-label"][k])


class DriftLensDetector(Detector):
    """DriftLens (Greco et al.) with the authors' code, used as a black box.

    Offline phase (first ``n_ref + n_thr`` samples, nothing is monitored):
      1. scaling from the first 300 samples; OnlineGNB trained on the first
         ``n_train`` (=1000) LABELLED samples and then frozen -> predicted
         labels Y_hat for every sample (labels are not used after this).
         If ``y`` is None the 'labels' are KMeans(n_classes) clusters of the
         first ``n_train`` samples (a nearest-centroid classifier is frozen).
      2. ``DriftLens.estimate_baseline`` on the embeddings (= standardised
         features) and Y_hat of samples [0, n_ref)  (batch_n_pc=min(150,D),
         per_label_n_pc=min(75,D) as in the README, capped by the sample size).
      3. ``DriftLens.random_sampling_threshold_estimation`` on samples
         [n_ref, n_ref+n_thr) (the README uses a held-out set, E_test, for this),
         ``n_samples`` random windows of size w drawn with replacement, composition
         proportional to the predicted-label frequencies; the threshold is the
         MAXIMUM per-batch Frechet distance over these windows (the
         package returns them sorted descending; the paper's rule).
    Online phase: consecutive disjoint windows of w samples, per-batch distance
      from ``DriftLens.compute_window_distribution_distances`` (Frechet distance
      to the baseline); alarm at the last index of a window whose distance > threshold.
    Reset (NOT part of the original method, which is offline-baseline): after an alarm the
      next ``n_ref`` samples re-estimate the baseline and the following ``n_thr``
      samples the threshold (the classifier stays frozen).

    GPU: see the module docstring (call-time substitution of the package's mean,
    covariance and Frechet-distance functions and GPU PCA transforms; the package
    is not edited).
    """
    name = "DriftLens"
    supervised = False
    needs_train_labels = True
    uses_gpu = True

    def __init__(self, w: int = 150, n_train: int = 1000, n_ref: int = 1000, n_thr: int = 1000,
                 n_samples: int = 500, batch_n_pc: int = 150, per_label_n_pc: int = 75,
                 n_classes: int = 3, margin: float = 0.0):
        self.w, self.n_train, self.n_ref, self.n_thr = w, n_train, n_ref, n_thr
        self.n_samples, self.batch_n_pc, self.per_label_n_pc = n_samples, batch_n_pc, per_label_n_pc
        self.n_classes, self.margin = n_classes, margin
        self._lin = None

    def params(self):
        return dict(library="driftlens 0.1.4 (original source, vendored)", w=self.w,
                    n_train=self.n_train, n_ref=self.n_ref, n_thr=self.n_thr,
                    threshold_n_samples=self.n_samples, batch_n_pc=self.batch_n_pc,
                    per_label_n_pc=self.per_label_n_pc, threshold_rule="max over sampled windows",
                    margin=self.margin, reset="re-estimate baseline (n_ref) and threshold (n_thr) after alarm")

    # -- helpers ----------------------------------------------------------
    def _fit(self, E, Yh, labels, thr_seed):
        DL = _import_driftlens()
        n_ref = self.n_ref
        Eb, Yb = E[:n_ref], Yh[:n_ref]
        Et, Yt = E[n_ref:], Yh[n_ref:]
        D = E.shape[1]
        # per-label statistics need a few samples per window: drop labels that are
        # (nearly) absent (package would produce NaN covariances / sqrtm errors)
        labels = [l for l in labels if (Yb == l).sum() >= 20
                  and int(self.w * (Yt == l).mean()) >= 5]
        cnt = np.array([(Yb == l).sum() for l in labels])
        bpc = int(min(self.batch_n_pc, D, len(Eb) - 1))
        lpc = int(min(self.per_label_n_pc, D, cnt.min() - 1))
        dl = DL()
        dl.estimate_baseline(E=Eb, Y=Yb, label_list=list(labels), batch_n_pc=bpc, per_label_n_pc=lpc)
        if self._lin is not None:
            self._lin.wrap_pca(dl)
        keep = np.isin(Yt, labels)       # samples of dropped (rare) labels are not sampled
        Et, Yt = Et[keep], Yt[keep]
        tot = float(sum((Yt == l).sum() for l in labels))
        props = {str(l): float((Yt == l).sum()) / tot for l in labels}
        with _numpy_seed(thr_seed), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            per_batch, _ = dl.random_sampling_threshold_estimation(
                label_list=list(labels), E=Et, Y=Yt, batch_n_pc=bpc, per_label_n_pc=lpc,
                window_size=self.w, n_samples=self.n_samples, flag_shuffle=True,
                flag_replacement=True, proportional_flag=True, proportions_dict=props)
        thr = float(np.max(np.real(per_batch)))
        return dl, thr * (1.0 + self.margin)

    @staticmethod
    def _distance(dl, Ew, Yw):
        """Per-batch Frechet distance via the package routine.  If a label is
        absent from the window the package's per-label step raises (empty PCA
        input); then only the per-batch part of the same routine is evaluated
        with the package's own helpers (identical formula, see
        driftlens.py::_compute_frechet_distribution_distances, batch block)."""
        try:
            return float(np.real(dl.compute_window_distribution_distances(Ew, Yw)["per-batch"]))
        except ValueError:
            from driftlens import _frechet_drift_distance as fdd
            b = dl.baseline
            Er = b.get_batch_PCA_model().transform(Ew)
            return float(np.real(fdd.frechet_distance(
                b.get_batch_mean_vector(), fdd.get_mean(Er),
                b.get_batch_covariance_matrix(), fdd.get_covariance(Er))))

    def _labels(self, Xs, y, seed):
        n = self.n_train
        if y is not None:
            ytr = np.asarray(y[:n]).astype(np.int64)
            K = int(ytr.max()) + 1
            m = OnlineGNB(K, Xs.shape[1])
            for i in range(n):
                m.learn(Xs[i], int(ytr[i]))
            pred = np.array([m.predict(x) for x in Xs], dtype=np.int64)
            return pred, list(range(K))
        from sklearn.cluster import KMeans
        km = KMeans(self.n_classes, n_init=5, random_state=seed).fit(Xs[:n])
        return km.predict(Xs).astype(np.int64), list(range(self.n_classes))

    def run(self, X, y=None, seed: int = 0):
        if gpu.device() is None:                  # DECK_DEVICE=cpu: the package as published
            return self._run_impl(X, y, seed)
        with _gpu_linalg() as lin:
            self._lin = lin
            try:
                return self._run_impl(X, y, seed)
            finally:
                self._lin = None

    def _run_impl(self, X, y=None, seed: int = 0):
        X = np.asarray(X, dtype=np.float64)
        T = len(X)
        n0 = min(300, T)
        mu = X[:n0].mean(0)
        sd = X[:n0].std(0)
        sd[sd < 1e-8] = 1.0
        Xs = (X - mu) / sd
        Yh, labels = self._labels(Xs, y, seed)
        alarms: List[int] = []
        start = 0
        n_off = self.n_ref + self.n_thr
        k = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            while start + n_off + self.w <= T:
                dl, thr = self._fit(Xs[start:start + n_off], Yh[start:start + n_off], labels,
                                    seed * 100003 + k)
                k += 1
                t = start + n_off
                fired = False
                while t + self.w <= T:
                    d = self._distance(dl, Xs[t:t + self.w], Yh[t:t + self.w])
                    t += self.w
                    if d > thr:
                        alarms.append(t - 1)
                        start = t
                        fired = True
                        break
                if not fired:
                    break
        return np.asarray(alarms, dtype=np.int64)


ALL = dict(SUPERVISED, KSWIN=KSWINPCA, DriftLens=DriftLensDetector)


# ---------------------------------------------------------------------------
# harness hooks: build a detector by display name; tuning grids
# (searched on the held-out streams; see notes/baselines_classic.md, Sec. 7)
# ---------------------------------------------------------------------------
GRIDS = {
    # "ext2" blocks: one step beyond every edge at which the held-out optimum lay after the
    # change to random change times
    "DDM": ([dict(drift_threshold=d, warm_start=w) for d in (2.5, 3.0, 4.0) for w in (30, 100)]
            + [dict(drift_threshold=2.0, warm_start=w) for w in (30, 100, 300)]
            + [dict(drift_threshold=d, warm_start=300) for d in (2.5, 3.0, 4.0)]
            # ext3
            + [dict(drift_threshold=1.5, warm_start=w) for w in (30, 100, 300, 1000)]
            + [dict(drift_threshold=d, warm_start=1000) for d in (2.0, 2.5, 3.0, 4.0)]
            # ext4
            + [dict(drift_threshold=1.0, warm_start=w) for w in (30, 100, 300, 1000, 3000)]
            + [dict(drift_threshold=d, warm_start=3000) for d in (1.5, 2.0, 2.5, 3.0, 4.0)]
            # ext5
            + [dict(drift_threshold=0.5, warm_start=w) for w in (30, 100, 300, 1000, 3000)]),
    "EDDM": ([dict(alpha=a, beta=b) for a, b in ((0.95, 0.90), (0.98, 0.95), (0.90, 0.80))]
             + [dict(alpha=0.99, beta=0.97)]),
    "ADWIN": [dict(delta=d) for d in (0.0005, 0.002, 0.01, 0.05)],
    # ext7 (1e-5): the step 1e-3 -> 1e-4 gained 0.010 in F1 over the 80 tuning runs;
    # ext8 (1e-6): the step 1e-4 -> 1e-5 gained 0.019
    "HDDM-A": [dict(drift_confidence=c, warning_confidence=5 * c) for c in (1e-4, 1e-3, 1e-2, 5e-2, 0.1, 1e-5, 1e-6)],
    "HDDM-W": ([dict(lambda_val=l, drift_confidence=c, warning_confidence=5 * c)
                for l in (0.01, 0.02, 0.05) for c in (1e-3, 1e-2)]
               + [dict(lambda_val=0.005, drift_confidence=c, warning_confidence=5 * c) for c in (1e-3, 1e-2, 5e-2)]
               + [dict(lambda_val=l, drift_confidence=5e-2, warning_confidence=0.25) for l in (0.01, 0.02, 0.05)]
               # ext3
               + [dict(lambda_val=0.002, drift_confidence=c, warning_confidence=5 * c) for c in (1e-3, 1e-2, 5e-2)]),
    "PH": ([dict(threshold=t, delta=d) for t in (10.0, 25.0, 50.0, 100.0) for d in (0.005, 0.05)]
           + [dict(threshold=5.0, delta=d) for d in (0.005, 0.05, 0.5)]
           + [dict(threshold=t, delta=0.5) for t in (10.0, 25.0, 50.0, 100.0)]
           # ext7: delta = 0.0005 (delta = 0.005 was the lower edge)
           + [dict(threshold=t, delta=0.0005) for t in (5.0, 10.0, 25.0, 50.0, 100.0)]),
    "STEPD": ([dict(alpha_drift=a, window=w) for a in (0.0003, 0.003, 0.01) for w in (20, 30, 50)]
              + [dict(alpha_drift=0.03, window=w) for w in (10, 20, 30, 50)]
              + [dict(alpha_drift=a, window=10) for a in (0.0003, 0.003, 0.01)]
              # ext7: window = 100 (the step 30 -> 50 gained 0.028 in F1 over the 80 tuning runs)
              + [dict(alpha_drift=a, window=100) for a in (0.0003, 0.003, 0.01, 0.03)]
              # ext8: window = 200 and alpha = 0.1 (window 50 -> 100 gained 0.026, alpha 0.01 -> 0.03 gained 0.016)
              + [dict(alpha_drift=a, window=200) for a in (0.003, 0.01, 0.03, 0.1)]
              + [dict(alpha_drift=0.1, window=w) for w in (50, 100)]
              # ext9: window = 400 (window 100 -> 200 gained 0.075)
              + [dict(alpha_drift=a, window=400) for a in (0.003, 0.01, 0.03, 0.1)]
              # ext10: window = 800 and alpha = 0.3 (window 200 -> 400 gained 0.061, alpha 0.03 -> 0.1 gained 0.041);
              # the window is bounded by 2,000 samples, the shortest stretch between two changes
              + [dict(alpha_drift=a, window=800) for a in (0.03, 0.1, 0.3)]
              + [dict(alpha_drift=0.3, window=400)]
              # ext11: window = 1,600 and alpha = 0.5 (window 400 -> 800 gained 0.060, alpha 0.1 -> 0.3 gained 0.039)
              + [dict(alpha_drift=a, window=1600) for a in (0.1, 0.3, 0.5)]
              + [dict(alpha_drift=0.5, window=800)]),
    # KSWIN and DriftLens: extended once beyond the edges of the held-out optimum (first block = original grid)
    "KSWIN": ([dict(alpha=a, window_size=ws, stat_size=ss) for a in (0.001, 0.005, 0.01)
               for ws, ss in ((100, 30), (200, 50))]
              + [dict(alpha=a, window_size=ws, stat_size=ss) for a in (0.0001, 0.0005)
                 for ws, ss in ((100, 30), (200, 50))]
              + [dict(alpha=a, window_size=400, stat_size=100) for a in (0.0001, 0.0005, 0.001, 0.005, 0.01)]
              + [dict(alpha=a, window_size=800, stat_size=200) for a in (0.0001, 0.0005, 0.001, 0.005, 0.01)]
              + [dict(alpha=a, window_size=1600, stat_size=400) for a in (0.0001, 0.0005, 0.001, 0.005, 0.01)]
              # ext4: a window of 3,000 samples, the earliest first change (domain bound)
              + [dict(alpha=a, window_size=3000, stat_size=750) for a in (0.0001, 0.0005, 0.001, 0.005, 0.01)]),
    "DriftLens": ([dict(w=w, margin=m) for w in (100, 150, 300) for m in (0.0, 0.1, 0.25)]
                  + [dict(w=w, margin=m) for w in (100, 150, 300) for m in (0.5, 1.0)]
                  + [dict(w=w, margin=m) for w in (500, 800) for m in (0.0, 0.1, 0.25, 0.5, 1.0)]
                  + [dict(w=w, margin=-0.1) for w in (100, 150, 300, 500, 800)]),
}


def build(name: str, **params) -> Detector:
    return ALL[name](**params)


def grid(name: str):
    return [dict(g) for g in GRIDS[name]]
