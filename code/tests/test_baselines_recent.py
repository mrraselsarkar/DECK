"""Sanity checks for deck.baselines_recent (QT-EWMA, QuantTree, EI-kMeans).

Run as a script for the full report (prints measured numbers):
    python tests/test_baselines_recent.py [--quick] [--skip-runtime]
or with pytest (the assertions are loose; the printed numbers are the result).

(a) i.i.d. N(0, I_10), T = 20,000, several seeds, arl0 = 5,000: false-alarm
    rate (alarms per sample) vs the target 1/arl0 and the implied number of
    alarms per stream T/arl0 = 4.
(b) 1-SD mean shift in 3 of 10 dimensions every 4,000 samples (the mean of dims
    0-2 alternates 0 / +1 / 0 / ...): detection delay of the first alarm after
    each change (alarms before the next change are counted as detections;
    alarms that fall inside a segment before a change that is not yet
    detected count as false alarms).
(c) runtime on 60,000 x 3,600 Gaussian data.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deck.baselines_recent import QTEWMA, QuantTreeCD, EIkMeans  # noqa: E402

METHODS = {
    "QT-EWMA": lambda a: QTEWMA(arl0=a),
    "QuantTree": lambda a: QuantTreeCD(arl0=a),
    "EI-kMeans": lambda a: EIkMeans(arl0=a),
}


def null_rate(make, seeds, T=20000, d=10, arl0=5000):
    n_alarm, per_stream, monitored = 0, [], 0
    for s in seeds:
        X = np.random.default_rng(1000 + s).standard_normal((T, d))
        det = make(arl0)
        a = det.run(X, seed=s)
        assert np.all(np.diff(a) > 0)
        per_stream.append(len(a))
        n_alarm += len(a)
        # samples actually monitored: each segment spends N samples on its reference set
        monitored += max(T - (len(a) + 1) * det.N, 1)
    return n_alarm / monitored, float(np.mean(per_stream)), per_stream


def shift_stream(seed, T=20000, d=10, period=4000, shift=1.0):
    X = np.random.default_rng(2000 + seed).standard_normal((T, d))
    for k, s in enumerate(range(0, T, period)):
        X[s:s + period, :3] += (k % 2) * shift
    return X


def delays(make, seeds, T=20000, d=10, period=4000, arl0=5000):
    cps = list(range(period, T, period))
    D, missed, false_alarms = [], 0, 0
    for s in seeds:
        X = shift_stream(s, T, d, period)
        a = make(arl0).run(X, seed=s)
        for i, c in enumerate(cps):
            nxt = cps[i + 1] if i + 1 < len(cps) else T
            hit = a[(a >= c) & (a < nxt)]
            if hit.size:
                D.append(int(hit[0] - c))
            else:
                missed += 1
        # alarms are false when the first alarm after a change is not the first alarm of the
        # segment; count the alarms in excess of one per segment
        seg = np.searchsorted(cps, a, side="right")
        for g in np.unique(seg):
            false_alarms += int((seg == g).sum()) - 1
    return D, missed, false_alarms


def run_null(seeds, arl0=5000):
    print("(a) null i.i.d. N(0,I_10), T=20000, arl0=%d, %d seeds; target alarms/stream=%.1f"
          % (arl0, len(seeds), 20000 / arl0))
    for name, mk in METHODS.items():
        t = time.time()
        rate, per, lst = null_rate(mk, seeds, arl0=arl0)
        print("  %-10s rate=%.2e /monitored sample (target %.2e)  alarms/stream=%.2f  per-seed=%s  [%.0fs]"
              % (name, rate, 1.0 / arl0, per, lst, time.time() - t))
        yield name, rate


def run_shift(seeds, arl0=5000):
    print("(b) 1-SD mean shift in 3/10 dims every 4000 samples, arl0=%d, %d seeds" % (arl0, len(seeds)))
    for name, mk in METHODS.items():
        t = time.time()
        D, missed, fa = delays(mk, seeds, arl0=arl0)
        print("  %-10s detected=%d missed=%d  mean delay=%.0f median=%.0f  extra alarms=%d  [%.0fs]"
              % (name, len(D), missed, np.mean(D) if D else float("nan"),
                 np.median(D) if D else float("nan"), fa, time.time() - t))
        yield name, D, missed


def run_runtime(T=60000, d=3600, arl0=5000):
    print("(c) runtime on %d x %d Gaussian (float32), arl0=%d, single thread" % (T, d, arl0))
    X = np.random.default_rng(5).standard_normal((T, d)).astype(np.float32)
    for name, mk in METHODS.items():
        t, c = time.time(), time.process_time()
        a = mk(arl0).run(X, seed=0)
        print("  %-10s wall %.1fs, cpu %.1fs, %d alarms" % (name, time.time() - t,
                                                           time.process_time() - c, len(a)))


# ---- pytest entry points (loose) ------------------------------------------
def test_null_rate_not_wild():
    for name, rate in run_null(range(3)):
        assert rate < 20.0 / 5000          # within 20x of the target on 3 short streams


def test_shift_detected():
    for name, D, missed in run_shift(range(2)):
        assert len(D) >= 2


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    seeds = range(5 if quick else 20)
    list(run_null(seeds))
    list(run_shift(range(5 if quick else 20)))
    if "--skip-runtime" not in sys.argv:
        run_runtime()
