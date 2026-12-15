"""PPG-DaLiA loader for the drift-detection benchmark (CPU file input/output).

Source: Reiss, Indlekofer, Schmidt, Van Laerhoven, "Deep PPG: Large-Scale
Heart Rate Estimation with Convolutional Neural Networks", Sensors 2019.
UCI Machine Learning Repository, data set id 495 (PPG-DaLiA).
Licence: CC BY 4.0.

Fixed pre-registered rules (must not be changed):
  * Files: the fifteen synchronized subject files S1 to S15 (SX/SX.pkl).
  * Channels (3): wrist accelerometer (Empatica E4, 32 Hz), as recorded;
    no resampling.
  * Activity labels (4 Hz) are repeated to the accelerometer rate
    (8 samples per label).
  * Rows with activity 0 (transient) are removed.
  * Missing values: forward fill per channel; leading gaps filled backward
    (applied within the retained stream; NaN statistics are taken before
    the fill).
  * One stream per subject, in recorded order, raw sensor units (no scaling,
    no normalization).
  * A documented change point is every position (0-based index into the
    retained stream) at which the activity ID differs from the one of the
    preceding retained sample. None is merged, moved or dropped.
  * A subject enters the benchmark when its retained stream holds at least
    two documented change points. No other exclusion.
  * Length mismatch: n = min(len(ACC) // 8, len(activity)) labels; the first
    8*n accelerometer samples and first n labels are kept.

Security: the subject pickles are untrusted. They are read only through a
restricted unpickler (pickle.Unpickler subclass with a whitelist in
find_class) that permits numpy array reconstruction and plain builtins and
raises pickle.UnpicklingError for anything else.

This module does CPU file input/output only (the project otherwise runs on
the GPU; data loading is an allowed CPU part). Nothing is read at import time.
Dependencies: numpy, pandas and the standard library.
"""
import os
import io
import json
import pickle

import numpy as np
import pandas as pd

ROOT = os.environ.get(
    "DECK_REALDRIFT_ROOT",
    "data/RealDrift",
)
SUBJECTS = ["S%d" % i for i in range(1, 16)]
CHANNELS = ["wrist_acc_x", "wrist_acc_y", "wrist_acc_z"]
ACC_RATE = 32
LABEL_RATE = 4
REPEAT = ACC_RATE // LABEL_RATE  # 8

ALLOWED_CLASSES = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "set"),
    ("builtins", "bytes"),
    ("builtins", "str"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "object"),
    ("__builtin__", "dict"),
    ("__builtin__", "list"),
    ("__builtin__", "tuple"),
    ("__builtin__", "set"),
    ("__builtin__", "str"),
    ("__builtin__", "int"),
    ("__builtin__", "float"),
    ("__builtin__", "object"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED_CLASSES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError("forbidden class %s.%s" % (module, name))


def restricted_load(path):
    with open(path, "rb") as f:
        return RestrictedUnpickler(f, encoding="latin1").load()


def _pkl_path(name):
    return os.path.join(ROOT, "PPG_DaLiA", "extracted", "PPG_FieldStudy", name, name + ".pkl")


def _cache_path(name):
    return os.path.join(ROOT, "cache", "dalia_%s.npz" % name)


def _raw_path(name):
    return os.path.join(ROOT, "cache", "dalia_raw_%s.npz" % name)


def _read_raw(name):
    """Restricted-unpickle one subject; keep only wrist ACC and activity."""
    d = restricted_load(_pkl_path(name))
    acc = np.asarray(d["signal"]["wrist"]["ACC"], dtype=np.float64)
    act = np.asarray(d["activity"]).reshape(-1)
    del d
    return acc, act


def build_stream(acc, act):
    """Apply the fixed rules. Returns X, y, drifts and a facts dict."""
    n_acc, n_lab = len(acc), len(act)
    n = min(n_acc // REPEAT, n_lab)
    acc = np.asarray(acc[: REPEAT * n], dtype=np.float64)
    lab = np.asarray(act[:n]).astype(np.int64)
    y_full = np.repeat(lab, REPEAT)
    keep = y_full != 0
    X = acc[keep]
    y = y_full[keep]
    nan_frac = float(np.isnan(X).mean()) if X.size else 0.0
    nan_per_channel = [float(np.isnan(X[:, c]).mean()) for c in range(X.shape[1])]
    X = pd.DataFrame(X).ffill().bfill().to_numpy()
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int64)
    drifts = (np.nonzero(y[1:] != y[:-1])[0] + 1).tolist()
    facts = dict(raw_acc_len=int(n_acc), label_len=int(n_lab),
                 mismatch_acc_minus_8x_labels=int(n_acc - REPEAT * n_lab),
                 n_labels_used=int(n), retained=int(len(y)),
                 nan_fraction_before_fill=nan_frac,
                 nan_fraction_per_channel=nan_per_channel)
    return X, y, drifts, facts


def _segments(y, drifts):
    b = [0] + list(drifts) + [len(y)]
    return [[int(y[b[i]]), int(b[i + 1] - b[i])] for i in range(len(b) - 1)]


def load(name):
    """X float32 (T, 3) C-contiguous, y int64 (T,), drifts sorted int list.

    Cache: ROOT/cache/dalia_<name>.npz (X, y, drifts, plus fact arrays);
    the pickle is read (restricted unpickler) only when the cache is missing.
    """
    if name not in SUBJECTS:
        raise ValueError("unknown subject %r" % (name,))
    cp = _cache_path(name)
    if not os.path.exists(cp):
        acc, act = _read_raw(name)
        X, y, drifts, facts = build_stream(acc, act)
        np.savez(cp, X=X, y=y, drifts=np.asarray(drifts, dtype=np.int64),
                 facts=np.frombuffer(json.dumps(facts).encode("utf-8"), dtype=np.uint8))
        del acc, act
    z = np.load(cp)
    X = np.ascontiguousarray(z["X"], dtype=np.float32)
    y = np.ascontiguousarray(z["y"], dtype=np.int64)
    drifts = [int(v) for v in z["drifts"]]
    return X, y, drifts


def _facts(name):
    load(name)
    z = np.load(_cache_path(name))
    return json.loads(bytes(z["facts"].tolist()).decode("utf-8"))


def eligible():
    """Subjects with at least two change points, in subject order."""
    return [s for s in SUBJECTS if len(load(s)[2]) >= 2]


def summary():
    """Per-subject facts written to the report."""
    out = {}
    for s in SUBJECTS:
        X, y, drifts = load(s)
        f = _facts(s)
        seg = _segments(y, drifts)
        lens = np.array([L for _, L in seg])
        out[s] = dict(
            raw_acc_len=f["raw_acc_len"], label_len=f["label_len"],
            mismatch_acc_minus_8x_labels=f["mismatch_acc_minus_8x_labels"],
            n_labels_used=f["n_labels_used"], retained=int(len(y)),
            nan_fraction_before_fill=f["nan_fraction_before_fill"],
            nan_fraction_per_channel=f["nan_fraction_per_channel"],
            activity_sequence=seg, change_points=drifts,
            n_change_points=len(drifts), eligible=len(drifts) >= 2,
            segment_len_min=int(lens.min()),
            segment_len_median=float(np.median(lens)),
            segment_len_max=int(lens.max()),
        )
    return out
