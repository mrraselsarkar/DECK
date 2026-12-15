"""Event-level evaluation of drift detectors.

Each true drift nu_j owns the detection window [nu_j, e_j) with
e_j = min(nu_j + tol, nu_{j+1}, T).  The first alarm inside the window is a
true detection (delay = alarm - nu_j).  Further alarms inside the same window
are redundant: they are not false alarms, but they lower precision.
Alarms outside every window are false alarms.

precision = detections / alarms        (strict: redundant alarms count against)
recall    = detections / drifts
F1        = harmonic mean (0 when no alarm or no detection)
FA/1000   = false alarms per 1,000 monitored samples
"""
from __future__ import annotations

from typing import Dict, Sequence
import numpy as np


def evaluate(alarms: Sequence[int], drifts: Sequence[int], T: int,
             tol: int, start: int = 0) -> Dict[str, float]:
    a = np.sort(np.asarray(alarms, dtype=np.int64))
    a = a[a >= start]
    d = np.sort(np.asarray(drifts, dtype=np.int64))
    ends = np.minimum(d + tol, np.append(d[1:], T)) if d.size else d
    detected, delays = 0, []
    in_window = np.zeros(a.size, dtype=bool)
    for nu, e in zip(d, ends):
        hit = np.nonzero((a >= nu) & (a < e))[0]
        in_window[hit] = True
        if hit.size:
            detected += 1
            delays.append(int(a[hit[0]] - nu))
    n_alarm = int(a.size)
    n_fa = int((~in_window).sum())
    monitored = max(T - start, 1)
    prec = detected / n_alarm if n_alarm else 0.0
    rec = detected / d.size if d.size else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "n_alarms": n_alarm,
        "n_drifts": int(d.size),
        "detected": int(detected),
        "false_alarms": n_fa,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "fa_per_1000": 1000.0 * n_fa / monitored,
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "median_delay": float(np.median(delays)) if delays else float("nan"),
    }


def null_summary(alarms: Sequence[int], T: int, start: int = 0) -> Dict[str, float]:
    """For drift-free streams: false alarms per 1,000 samples and the
    (censored) average run length estimate (monitored samples / alarms)."""
    a = np.asarray(alarms)
    a = a[a >= start]
    monitored = max(T - start, 1)
    return {"n_alarms": int(a.size),
            "fa_per_1000": 1000.0 * a.size / monitored,
            "arl_hat": monitored / a.size if a.size else float("inf")}
