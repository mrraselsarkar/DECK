"""Tests / sanity checks for deck.baselines_classic.

Run as a script from the code folder:
    python tests/test_baselines_classic.py            # full report (a few minutes)
    python tests/test_baselines_classic.py --quick    # fewer seeds / shorter
    python tests/test_baselines_classic.py --big      # + DriftLens timing at D=3600
or with pytest (assert-based checks use the quick settings).
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from deck.baselines_classic import (SUPERVISED, KSWINPCA, DriftLensDetector, PH, ADWIN)
from deck.synthetic import ar1_stream
from deck.learner import prequential

T0 = 5000


# ---------------------------------------------------------------- streams
def gauss3(T=10000, D=10, seed=0, drift="cycle", t0=T0):
    """3 Gaussian classes (means ~N(0,1.2^2 I), unit covariance).  drift='cycle':
    labels y -> (y+1) mod 3 after t0 (full real concept drift); 'swap': classes
    0 and 1 exchange labels; 'none': no drift."""
    r = np.random.default_rng(seed)
    M = r.standard_normal((3, D)) * 1.2
    y = r.integers(0, 3, T)
    X = M[y] + r.standard_normal((T, D))
    yl = y.copy()
    if drift == "cycle":
        yl[t0:] = (y[t0:] + 1) % 3
    elif drift == "swap":
        m = y[t0:]
        yl[t0:] = np.where(m == 0, 1, np.where(m == 1, 0, m))
    return X, yl


def sea_river(T=10000, seed=0, t0=T0):
    """river SEA generator, concept variant 0 then 3 (abrupt switch at t0)."""
    from river.datasets import synth
    g1 = synth.SEA(variant=0, seed=seed)
    g2 = synth.SEA(variant=3, seed=seed + 1)
    X, y = [], []
    for i, ((x, l), (x2, l2)) in enumerate(zip(g1.take(T), g2.take(T))):
        xx, ll = (x, l) if i < t0 else (x2, l2)
        X.append([xx[0], xx[1], xx[2]])
        y.append(int(ll))
    return np.array(X, float), np.array(y)


def shift_stream(T=20000, kind="iid", seed=0, t0=T0, D=20, k=3, delta=1.0):
    """N(0,I_D) (or AR(1) phi=0.8) stream; mean shift of `delta` s.d. in the first k
    coordinates at t0.  Labels: 3 classes by thresholding (at the 1/3, 2/3 quantiles of
    the first 1000 samples) a FIXED linear function of the first 5 coordinates."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((T, D)) if kind == "iid" else ar1_stream(T, D, 0.8, r)
    if delta:
        X[t0:, :k] += delta
    s = X[:, :5].sum(1)
    q = np.quantile(s[:1000], [1 / 3, 2 / 3])
    return X, np.digitize(s, q).astype(np.int64)


def _score(alarms, t0=T0, start=0):
    a = np.asarray(alarms)
    pre = int(((a < t0) & (a >= start)).sum())
    post = a[a >= t0]
    return pre, (int(post[0] - t0) if len(post) else None), len(post)


# --------------------------------------------------------------- (i) known drift
def test_supervised_known_drift(seeds=5, verbose=True):
    out = {}
    for mode in ["cycle", "swap", "sea"]:
        for name, cls in SUPERVISED.items():
            rows = []
            for s in range(seeds):
                X, y = sea_river(seed=s) if mode == "sea" else gauss3(seed=s, drift=mode)
                rows.append(_score(cls().run(X, y, seed=s)))
            out[(mode, name)] = rows
            if verbose:
                dl = [r[1] for r in rows]
                det = [d for d in dl if d is not None]
                print(f"[i] {mode:5s} {name:7s} detected {len(det)}/{seeds}  "
                      f"median delay {np.median(det) if det else float('nan'):7.1f}  "
                      f"false alarms before t0 (sum {seeds} seeds) {sum(r[0] for r in rows)}")
    return out


# --------------------------------------------------------------- (ii) no drift
def test_supervised_false_alarms(seeds=3, T=20000, verbose=True):
    res = {}
    for name, cls in SUPERVISED.items():
        n = 0
        for s in range(seeds):
            X, y = gauss3(T=T, seed=100 + s, drift="none")
            n += len(cls().run(X, y, seed=s))
        res[name] = 1000.0 * n / (seeds * T)
        if verbose:
            print(f"[ii] {name:7s} false alarms / 1000 samples (iid 3-class Gaussian, T={T}): {res[name]:.3f}")
    return res


# --------------------------------------------------------------- (iii) unsupervised
def test_unsupervised(seeds=3, T=20000, verbose=True):
    res = {}
    dets = {"KSWIN": (KSWINPCA, 300), "DriftLens": (DriftLensDetector, 2000)}
    for name, (cls, start) in dets.items():
        for kind in ["iid", "ar1"]:
            fa, tot, delays = 0, 0, []
            for s in range(seeds):
                X0, y0 = shift_stream(T, kind, 200 + s, delta=0.0)
                a = cls().run(X0, y0, seed=s)
                fa += len(a)
                tot += T - start
                X1, y1 = shift_stream(T, kind, 300 + s, delta=1.0)
                a1 = cls().run(X1, y1, seed=s)
                delays.append(_score(a1, start=start))
            res[(name, kind)] = dict(fa_per_1000=1000.0 * fa / tot, delays=delays)
            if verbose:
                d = [r[1] for r in delays]
                print(f"[iii] {name:9s} {kind:3s}: false alarms/1000 (no drift, T={T}, counted after "
                      f"burn-in {start}) = {1000.0 * fa / tot:.3f};  shift of 1 s.d. in 3/20 coords at "
                      f"t=5000: delays {d}, pre-drift alarms {[r[0] for r in delays]}")
    return res


def test_supervised_on_shift_stream(seeds=3, verbose=True):
    """Informational: supervised detectors on the covariate shift of (iii)."""
    for name, cls in SUPERVISED.items():
        rows = [_score(cls().run(*shift_stream(20000, "iid", 300 + s), seed=s)) for s in range(seeds)]
        if verbose:
            print(f"[iii-sup] {name:7s} (pure covariate shift; error rate hardly moves) "
                  f"delays {[r[1] for r in rows]} pre-drift alarms {[r[0] for r in rows]}")


# --------------------------------------------------------------- (iv) timing
def test_timing(big=False, verbose=True):
    X, y = gauss3(T=10000, seed=0, drift="none")
    t = time.perf_counter(); prequential(X, y); base = (time.perf_counter() - t) / len(y)
    res = {"learner only (OnlineGNB prequential)": base * 1e6}
    for name, cls in SUPERVISED.items():
        t = time.perf_counter(); cls().run(X, y); res[name] = (time.perf_counter() - t) / len(y) * 1e6
    Xu, yu = shift_stream(20000, "iid", 0)
    for name, cls in [("KSWIN", KSWINPCA), ("DriftLens", DriftLensDetector)]:
        t = time.perf_counter(); cls().run(Xu, yu); res[name + " (D=20)"] = (time.perf_counter() - t) / len(yu) * 1e6
    if big:
        r = np.random.default_rng(0)
        Xb = r.standard_normal((6000, 3600))
        yb = (Xb[:, :5].sum(1) > 0).astype(int) + (Xb[:, 5:10].sum(1) > 0)
        t = time.perf_counter(); DriftLensDetector().run(Xb, yb); res["DriftLens (D=3600, T=6000)"] = (time.perf_counter() - t) / 6000 * 1e6
        t = time.perf_counter(); KSWINPCA().run(Xb, yb); res["KSWIN (D=3600, T=6000)"] = (time.perf_counter() - t) / 6000 * 1e6
    if verbose:
        for k, v in res.items():
            print(f"[iv] {k:40s} {v:10.1f} us / sample")
    return res


# ------------------------------------------------------------------ pytest
def test_pytest_supervised_fire():
    out = test_supervised_known_drift(seeds=3, verbose=False)
    for (mode, name), rows in out.items():
        if mode == "sea":
            continue
        assert all(r[1] is not None and r[1] < 1000 for r in rows), (mode, name, rows)


def test_pytest_stepd_unit():
    from deck.baselines_classic import _STEPDCore
    d = _STEPDCore()
    r = np.random.default_rng(0)
    fired = None
    for t in range(600):
        e = int(r.random() < (0.1 if t < 300 else 0.6))
        if d.update(e):
            fired = t
            break
    assert fired is not None and 300 <= fired < 340


def test_pytest_driftlens_original_code():
    import deck.baselines_classic as bc
    DL = bc._import_driftlens()
    assert DL.__module__ == "driftlens.driftlens"
    X, y = shift_stream(6000, "iid", 1)
    a = DriftLensDetector().run(X, y)
    assert len(a) >= 1 and a[0] >= T0


def test_pytest_kswin_alpha():
    k = KSWINPCA()
    assert abs(k.params()["alpha_per_component"] - 0.001) < 1e-12


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    seeds = 2 if quick else 5
    test_supervised_known_drift(seeds)
    print()
    test_supervised_false_alarms(2 if quick else 3, 10000 if quick else 20000)
    print()
    test_unsupervised(2 if quick else 3, 10000 if quick else 20000)
    print()
    test_supervised_on_shift_stream(2 if quick else 3)
    print()
    test_timing(big="--big" in sys.argv)
