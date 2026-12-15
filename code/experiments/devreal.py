"""Real-drift development streams (bench "devreal").  Development data alone; no test stream is read.

Purpose: no earlier development set had real drift.  This module builds development streams with real
drift from two files of wing-beat recordings of the USP DS repository that belong to no test benchmark
(found by the end of their file names):

  inc_bal   ... incremental_balanced.csv      57,018 rows
  inc_imb   ... incremental_imbalanced.csv   452,044 rows

Both files hold wing-beat recordings in the order of a rising temperature (20 to 40 degrees Celsius
according to Souza et al., 2020), so the position in the file is a proxy of the temperature.  A
development stream reorders rows of one file after a random schedule.  No value is altered and
nothing is injected: every change in a stream is a change of the recording temperature.

  abrupt    segments of nearly constant temperature (shuffled rows of a narrow band of positions);
            the documented points are the segment boundaries, where the band jumps
  incabr    three passes in rising order with an abrupt reset between the passes;
            the documented points are the two resets
  increc    three passes: rising, falling, rising; the documented points are the two reversals
  gradual   a slow change, then a mixing period between two distant bands, then a slow change;
            the documented point is the start of the mixing period

The positions, the number and the size of the changes are drawn at random here and never read from a
test file.

Usage (from code/):
  python experiments/devreal.py gen          # build and describe the 24 realizations
Scoring goes through experiments/devloop.py with --sets devreal (tolerance 2,000).

CPU parts: reading the two CSV files and building the index arrays (file input and bookkeeping).
The detectors that run on these streams use the GPU as in bench.py.
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck import streams as S  # noqa: E402

SOURCES = {"inc_bal": "*/* incremental_balanced.csv", "inc_imb": "*/* incremental_imbalanced.csv"}
KINDS = ["abrupt", "incabr", "increc", "gradual"]
SEEDS = [0, 1, 2]
# validation seeds (bench "devrealv"): never used to design or tune, scored once per frozen candidate
VAL_SEEDS = [3, 4, 5]
# stream length and segment length per source (the balanced file is small, the other one is long)
T_MAX = {"inc_bal": 57000, "inc_imb": 150000}
SEG = {"inc_bal": (4000, 12000), "inc_imb": (12000, 36000)}
BAND = {"inc_bal": 0.15, "inc_imb": 0.06}     # width of a constant-temperature band, share of the file
MIN_JUMP = 0.30                                 # least distance between the centres of adjacent bands


def specs(bench="devreal"):
    seeds = SEEDS if bench == "devreal" else VAL_SEEDS
    return [dict(stream=s, kind=k, psi=None, seed=i) for s in SOURCES for k in KINDS for i in seeds]


def _source(name):
    os.makedirs(S.CACHE, exist_ok=True)
    cp = os.path.join(S.CACHE, f"devreal_src_{name}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    import glob
    hits = sorted(glob.glob(os.path.join(glob.escape(S.ROOT), SOURCES[name])))
    if len(hits) != 1:
        raise FileNotFoundError(f"{SOURCES[name]}: {len(hits)} matching files under {S.ROOT}")
    df = S._read_csv(hits[0])
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    _, y = np.unique(df.iloc[:, -1].astype(str).to_numpy(), return_inverse=True)
    np.savez(cp, X=X, y=y.astype(np.int64))
    return X, y.astype(np.int64)


def _band(center, width, n_rows):
    lo = int(max(0.0, center - width / 2) * n_rows)
    hi = int(min(1.0, center + width / 2) * n_rows)
    return lo, hi


def schedule(name, kind, seed, n_rows):
    """Row indices of the source in stream order and the documented change points."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{name}|{kind}".encode()) % 9973, 4099])
    lo_len, hi_len = SEG[name]
    if kind == "abrupt":
        n_seg = int(rng.integers(4, 7))
        w = BAND[name]
        centers = [float(rng.uniform(w / 2, 1 - w / 2))]
        while len(centers) < n_seg:
            c = float(rng.uniform(w / 2, 1 - w / 2))
            if abs(c - centers[-1]) >= MIN_JUMP:
                centers.append(c)
        idx, drifts, used = [], [], np.zeros(n_rows, dtype=bool)
        for c in centers:
            a, b = _band(c, w, n_rows)
            free = np.nonzero(~used[a:b])[0] + a
            n = int(min(rng.integers(lo_len, hi_len + 1), free.size))
            pick = rng.choice(free, size=n, replace=False)     # shuffled rows of the band
            used[pick] = True
            if idx:
                drifts.append(int(sum(len(v) for v in idx)))
            idx.append(pick)
        return np.concatenate(idx), drifts
    if kind in ("incabr", "increc"):
        total = min(T_MAX[name], n_rows)
        rows = rng.choice(n_rows, size=total, replace=False)
        share = rng.dirichlet([8.0, 8.0, 8.0])
        cut = np.cumsum((share * total).astype(int))[:2]
        parts = np.split(rows, cut)
        idx = []
        for j, p in enumerate(parts):
            p = np.sort(p)
            if kind == "increc" and j == 1:
                p = p[::-1]
            idx.append(p)
        return np.concatenate(idx), [int(v) for v in cut]
    if kind == "gradual":
        w = BAND[name]
        ca = float(rng.uniform(0.70, 0.90))                    # warm start
        cb = float(rng.uniform(0.10, 0.30))                    # cold end
        n1 = int(rng.integers(lo_len, hi_len + 1))
        nmix = int(rng.integers(1000, 3001))
        n3 = int(rng.integers(lo_len, hi_len + 1))
        used = np.zeros(n_rows, dtype=bool)

        def take(lo_u, hi_u, n, ordered, reverse=False):
            a, b = int(lo_u * n_rows), int(hi_u * n_rows)
            free = np.nonzero(~used[a:b])[0] + a
            pick = rng.choice(free, size=int(min(n, free.size)), replace=False)
            used[pick] = True
            if ordered:
                pick = np.sort(pick)
                if reverse:
                    pick = pick[::-1]
            return pick

        seg1 = take(ca - w / 2, ca + w / 2, n1, ordered=True, reverse=True)       # slow cooling
        pool_a = take(ca - w / 2, ca - w / 2 + 0.03, nmix, ordered=False)
        pool_b = take(cb - 0.015, cb + 0.015, nmix, ordered=False)
        p_b = np.linspace(0.0, 1.0, nmix)                                        # share of the new band
        from_b = rng.random(nmix) < p_b
        mix, ia, ib = [], 0, 0
        for fb in from_b:
            if (fb and ib < pool_b.size) or ia >= pool_a.size:
                if ib < pool_b.size:
                    mix.append(pool_b[ib])
                    ib += 1
            else:
                mix.append(pool_a[ia])
                ia += 1
        seg3 = take(cb, cb + w, n3, ordered=True)                                 # slow warming
        return np.concatenate([seg1, np.asarray(mix, dtype=np.int64), seg3]), [int(seg1.size)]
    raise ValueError(kind)


def path(spec):
    return os.path.join(S.CACHE, f"devreal_{spec['stream']}_{spec['kind']}_{spec['seed']}.npz")


def load(spec):
    cp = path(spec)
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    X, y = _source(spec["stream"])
    idx, drifts = schedule(spec["stream"], spec["kind"], int(spec["seed"]), len(X))
    Xs, ys = X[idx], y[idx]
    np.savez(cp, X=Xs, y=ys, drifts=np.asarray(drifts, dtype=np.int64), idx=idx)
    return Xs, ys, drifts


if __name__ == "__main__":
    for sp in specs():
        X, y, d = load(sp)
        gaps = np.diff([0] + d + [len(X)])
        print(f"{sp['stream']:8s} {sp['kind']:8s} seed {sp['seed']}  T={len(X):6d} D={X.shape[1]} "
              f"drifts={len(d)} at {d}  segments {gaps.min()}-{gaps.max()}", flush=True)
