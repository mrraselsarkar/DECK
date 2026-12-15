"""PAMAP2 Physical Activity Monitoring: one stream per subject with documented change points.

Source   : UCI Machine Learning Repository, data set id 231 (Reiss and Stricker, ISWC 2012),
           https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
Licence  : CC BY 4.0.
Layout   : readme.pdf of the archive: 54 columns per row = timestamp, activityID, heart rate,
           then 17 columns per IMU (temperature, 3 acc 16g, 3 acc 6g, 3 gyro, 3 mag,
           4 orientation) for hand, chest, ankle.

Pre-registered rules (fixed, not to be changed):
  * Files: the nine files of the Protocol folder (subject101 to subject109). Optional folder unused.
  * Rate: 100 Hz as recorded, no resampling.
  * Channels (27): for hand, chest and ankle IMU the 3-D acceleration of the 16 g sensor, the
    3-D gyroscope and the 3-D magnetometer. The 6 g accelerometer, orientation, heart rate and
    temperature are left out.
  * Rows with activity ID 0 (transient) are removed first.
  * Missing values (NaN) are then filled within the retained stream: forward fill per channel,
    leading gaps filled backward. NaN statistics are taken before the fill.
  * One stream per subject in recorded order, raw sensor units, no scaling or normalization.
  * A documented change point is every 0-based position in the retained stream at which the
    activity ID differs from the one of the preceding retained sample. None is merged, moved
    or dropped.
  * A subject enters the benchmark when its retained stream holds at least two change points.

This module is CPU file input/output only (the project otherwise runs on the GPU; data loading
is an allowed CPU part). No detector, test or model is applied here.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get(
    "DECK_REALDRIFT_ROOT",
    "data/RealDrift",
)
SUBJECTS = ["subject%d" % i for i in range(101, 110)]

_IMUS = ["hand", "chest", "ankle"]
_SENS = [("acc16", 1), ("gyro", 7), ("mag", 10)]  # offset inside the 17 IMU columns
CHANNELS = [
    "%s_%s_%s" % (imu, s, ax) for imu in _IMUS for s, _ in _SENS for ax in "xyz"
]
# 0-based column index in the 54-column row
_COLS = [3 + 17 * k + off + j for k in range(3) for _, off in _SENS for j in range(3)]
_ACT_COL = 1


def _paths(name):
    dat = os.path.join(ROOT, "PAMAP2", "PAMAP2_Dataset", "Protocol", name + ".dat")
    cache = os.path.join(ROOT, "cache", "pamap_%s.npz" % name)
    return dat, cache


def _longest_runs(nanmask):
    """Longest run of consecutive True per column of a (T, C) boolean array."""
    T, C = nanmask.shape
    out = np.zeros(C, dtype=np.int64)
    for c in range(C):
        m = nanmask[:, c]
        if not m.any():
            continue
        d = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        out[c] = int((ends - starts).max())
    return out


def _build(name):
    dat, _ = _paths(name)
    usecols = [_ACT_COL] + _COLS
    df = pd.read_csv(dat, sep=r"\s+", header=None, usecols=usecols, dtype=np.float64,
                     engine="c")
    raw_rows = len(df)
    arr = df[usecols].to_numpy()
    act = arr[:, 0]
    if np.isnan(act).any():
        raise ValueError("NaN activity id in %s" % name)
    keep = act != 0
    y = act[keep].astype(np.int64)
    Xr = arr[keep, 1:]
    nanmask = np.isnan(Xr)
    nan_frac = nanmask.mean(axis=0)
    nan_runs = _longest_runs(nanmask)
    nan_total = int(nanmask.sum())
    X = pd.DataFrame(Xr).ffill().bfill().to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("channel entirely NaN in %s" % name)
    X = np.ascontiguousarray(X, dtype=np.float32)
    drifts = (np.flatnonzero(y[1:] != y[:-1]) + 1).astype(np.int64)
    return X, y, drifts, dict(raw_rows=np.int64(raw_rows), nan_frac=nan_frac,
                              nan_runs=nan_runs, nan_total=np.int64(nan_total))


def _load_full(name):
    _, cache = _paths(name)
    if os.path.exists(cache):
        z = np.load(cache)
        if "raw_rows" in z.files:
            return {k: z[k] for k in z.files}
    X, y, drifts, extra = _build(name)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y, drifts=drifts, **extra)
    return dict(X=X, y=y, drifts=drifts, **extra)


def load(name):
    """Return (X float32 (T, 27) C-contiguous, y int64 (T,), drifts sorted list of int)."""
    d = _load_full(name)
    return (np.ascontiguousarray(d["X"], dtype=np.float32), d["y"].astype(np.int64),
            [int(v) for v in d["drifts"]])


def eligible():
    """Subjects with at least two documented change points, in subject order."""
    return [s for s in SUBJECTS if len(_load_full(s)["drifts"]) >= 2]


def _segments(y, drifts):
    b = [0] + list(drifts) + [len(y)]
    return [[int(y[b[i]]), int(b[i + 1] - b[i])] for i in range(len(b) - 1)]


def summary():
    """Per-subject facts plus global facts (the content of the data report)."""
    subj = {}
    for s in SUBJECTS:
        d = _load_full(s)
        y, drifts = d["y"], [int(v) for v in d["drifts"]]
        seg = _segments(y, drifts)
        lens = np.array([l for _, l in seg])
        subj[s] = dict(
            raw_rows=int(d["raw_rows"]),
            retained_rows=int(len(y)),
            nan_total_before_fill=int(d["nan_total"]),
            nan_fraction_per_channel={c: float(f) for c, f in zip(CHANNELS, d["nan_frac"])},
            longest_nan_run_per_channel={c: int(r) for c, r in zip(CHANNELS, d["nan_runs"])},
            longest_nan_run=int(d["nan_runs"].max()),
            activity_sequence=seg,
            change_points=drifts,
            n_change_points=len(drifts),
            eligible=len(drifts) >= 2,
            segment_length_min=int(lens.min()),
            segment_length_median=float(np.median(lens)),
            segment_length_max=int(lens.max()),
        )
    el = [s for s in SUBJECTS if subj[s]["eligible"]]
    return dict(
        subjects=subj,
        eligible_subjects=el,
        total_retained_samples=int(sum(subj[s]["retained_rows"] for s in SUBJECTS)),
        total_retained_samples_eligible=int(sum(subj[s]["retained_rows"] for s in el)),
        total_change_points=int(sum(subj[s]["n_change_points"] for s in SUBJECTS)),
        total_change_points_eligible=int(sum(subj[s]["n_change_points"] for s in el)),
    )
