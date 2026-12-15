"""Development streams for design checks of DECK (never used in a reported comparison).

Six streams of the USP DS repository that no benchmark of the paper uses are resampled exactly like
the semi-synthetic streams (four drift kinds, psi in {0, 0.9}, random change times).  Design
variants of DECK are compared here and on the held-out streams, never on the test streams.

Usage (from code/):
  python experiments/dev.py gen
  python experiments/dev.py run --bench dev --label NAME --det DECK --params '{"arl0": 5000, ...}'
  python experiments/dev.py run --bench heldout --label NAME --det DECKX --params '{...}'
  python experiments/dev.py show [--bench dev]

Results: results/dev/<bench>.jsonl, one line per (label, stream realization).
CPU parts: CSV loading and the Markov-chain resampling (bookkeeping); the detectors use the GPU
as in bench.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
from deck import streams as S  # noqa: E402
from experiments import bench as B  # noqa: E402

RES = os.path.join(os.path.dirname(CODE), "results", "dev")
os.makedirs(RES, exist_ok=True)
DEV_FILES = {"ForestCover": "Old datasets/ForestCoverType.csv",
             "Ozone": "Old datasets/Ozone.csv",
             "Outdoor": "Old datasets/Outdoor.csv",
             "Keystroke": "Old datasets/Keystroke.csv",
             "Luxembourg": "Old datasets/Luxembourg.csv",
             "SensorStream": "Old datasets/SensorStream.csv"}
DEV = list(DEV_FILES)
DEV_SEEDS = [200, 201]

# Native-order development streams (bench "devnat"): five USP DS "Old datasets" streams kept in
# their recorded order, so they carry their own autocorrelation and slow changes, with drifts
# injected exactly as on the native test streams.  Powersupply, Airlines and KDDCUP99 are used
# nowhere else; ForestCover and SensorStream also feed the resampled development streams above.
# None of them belongs to a test benchmark.
DEVNAT_FILES = {"Powersupply": "Old datasets/Powersupply.csv",
                "Airlines": "Old datasets/Airlines.csv",
                "ForestCover": "Old datasets/ForestCoverType.csv",
                "SensorStream": "Old datasets/SensorStream.csv",
                "KDDCUP99": "Old datasets/KDDCUP99.csv",
                # two files of wing-beat recordings of the same repository that no test benchmark uses
                # (incremental drift, no documented change points); drifts are injected as on the native
                # test streams.  A pattern with * is matched against the file names under the data root.
                "IncWingbeatB": "*/* incremental_balanced.csv",
                "IncWingbeatI": "*/* incremental_imbalanced.csv"}
# name-based seed components of these two streams, fixed at the values of the first runs
_NAME_HASH = {"IncWingbeatB": 595183306, "IncWingbeatI": 3031113538}
DEVNAT = list(DEVNAT_FILES)
DEVNAT_SEEDS = [300, 301]
DEVNAT_LEN = 40000          # contiguous segment length (the native test streams hold 8,564 to 82,250)
_FILES = {**DEV_FILES, **DEVNAT_FILES}


def name_hash(name):
    """Integer that seeds the segment position and the drift positions of a native-order stream."""
    return _NAME_HASH.get(name, zlib.crc32(name.encode()))


def _resolve(rel):
    """Path of a data file under the data root; a pattern with * must match exactly one file."""
    if "*" not in rel:
        return os.path.join(S.ROOT, rel)
    import glob
    hits = sorted(glob.glob(os.path.join(glob.escape(S.ROOT), rel)))
    if len(hits) != 1:
        raise FileNotFoundError(f"{rel}: {len(hits)} matching files under {S.ROOT}")
    return hits[0]


def load_dev(name):
    import pandas as pd
    cp = os.path.join(S.CACHE, f"dev_{name}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    df = pd.read_csv(_resolve(_FILES[name]), header=None, low_memory=False,
                     on_bad_lines="skip")
    lab = df.iloc[:, -1].astype(str).str.strip().to_numpy()
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    rows = np.isfinite(X).mean(1) > 0.5          # drops a header line
    X, lab = X[rows], lab[rows]
    X = X[:, np.isfinite(X).mean(0) > 0.9]
    med = np.nanmedian(X, axis=0)
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    X = X[:, X.std(0) > 1e-12]
    _, y = np.unique(lab, return_inverse=True)
    np.savez(cp, X=X.astype(np.float32), y=y.astype(np.int64))
    return X.astype(np.float32), y.astype(np.int64)


def dev_path(name, kind, psi, seed):
    return os.path.join(B.SS_DIR, f"dev_{name}_{kind}_{psi:.2f}_{seed}.npz")


def gen_one(args):
    name, kind, psi, seed = args
    p = dev_path(name, kind, psi, seed)
    if os.path.exists(p):
        return p
    X, y = load_dev(name)
    T = S.stream_length(len(X))
    st = S.make_semisynthetic(X, y, T, kind, psi, seed=1000 * seed + zlib.crc32(name.encode()) % 997,
                              gap_range=B.USP_GAP, first_range=B.USP_FIRST,
                              pos_seed=[seed, zlib.crc32(name.encode()) % 9973, zlib.crc32(kind.encode()) % 997,
                                        int(round(100 * psi)), 2027])
    np.savez(p, X=st.X, y=st.y, drifts=np.asarray(st.drifts), kinds=np.asarray(st.kinds))
    return p


def devnat_path(name, seed):
    return os.path.join(B.SS_DIR, f"devnat_{name}_{seed}.npz")


def make_devnat(name, seed):
    """A contiguous segment of DEVNAT_LEN samples in recorded order, drifts injected as on the
    native test streams (same spacing, magnitudes and alternation of mean and covariance drifts)."""
    p = devnat_path(name, seed)
    if os.path.exists(p):
        z = np.load(p)
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    X, y = load_dev(name)
    T = len(X)
    L = min(T, DEVNAT_LEN)
    h = name_hash(name) % 9973
    start = int(np.random.default_rng([seed, h, 2029]).integers(0, T - L + 1))
    Xs, ys = X[start:start + L], y[start:start + L]
    Xd, drifts, _ = S.inject_native(Xs, B.NATIVE_SPACING, seed=700 + seed, gap_range=B.NATIVE_GAP,
                                    first_range=B.NATIVE_FIRST, pos_seed=[seed, h, 2029])
    os.makedirs(B.SS_DIR, exist_ok=True)
    np.savez(p, X=Xd, y=ys, drifts=np.asarray(drifts), start=start)
    return Xd, ys, [int(v) for v in drifts]


# Wide-gap native-order development streams (bench "devnatwide"): the same seven sources in recorded
# order, fresh seeds (so fresh segments where the source is long enough), segments of up to
# B.WIDE_T samples and gaps between the injected drifts uniform on B.WIDE_GAP (2,000 to 12,000).
# A design check on development data alone: does the comparison on native-order streams change
# when a data-blind timer can no longer score well?  No test stream is read.
DEVNATWIDE_SEEDS = [310, 311, 312, 313]


def devnatwide_path(name, seed):
    return os.path.join(B.SS_DIR, f"devnatwide_{name}_{seed}.npz")


def make_devnatwide(name, seed):
    p = devnatwide_path(name, seed)
    if os.path.exists(p):
        z = np.load(p)
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    X, y = load_dev(name)
    T = len(X)
    L = min(T, B.WIDE_T)
    h = name_hash(name) % 9973
    start = int(np.random.default_rng([seed, h, 2033]).integers(0, T - L + 1))
    Xs, ys = X[start:start + L], y[start:start + L]
    Xd, drifts, _ = S.inject_native(Xs, B.NATIVE_SPACING, seed=700 + seed, gap_range=B.WIDE_GAP,
                                    first_range=B.NATIVE_FIRST, pos_seed=[seed, h, 2033])
    os.makedirs(B.SS_DIR, exist_ok=True)
    tmp = p[:-4] + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, X=Xd, y=ys, drifts=np.asarray(drifts), start=start)
    try:
        os.replace(tmp, p)
    except OSError:
        if not os.path.exists(p):
            raise
    return Xd, ys, [int(v) for v in drifts]


def specs(bench):
    if bench == "devnatwide":
        return [dict(stream=n, kind="native", psi=None, seed=s) for n in DEVNAT for s in DEVNATWIDE_SEEDS]
    if bench == "dev":
        return [dict(stream=n, kind=k, psi=psi, seed=s)
                for n in DEV for k in B.KINDS for psi in B.PSIS for s in DEV_SEEDS]
    if bench == "devnat":
        return [dict(stream=n, kind="native", psi=None, seed=s) for n in DEVNAT for s in DEVNAT_SEEDS]
    return B.stream_specs(bench)


def load(bench, spec):
    if bench == "devnatwide":
        return make_devnatwide(spec["stream"], spec["seed"])
    if bench == "devnat":
        return make_devnat(spec["stream"], spec["seed"])
    if bench == "dev":
        z = np.load(dev_path(spec["stream"], spec["kind"], spec["psi"], spec["seed"]))
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    return B.load_stream(bench, spec)


def build(det, params):
    if det == "DECKX":
        from deck.core_dev import DECKX
        return DECKX(**params)
    return B.build(det, params)


def job(args):
    bench, spec, label, det, params = args
    out = dict(bench=bench, label=label, det=det, params=params, **spec)
    try:
        X, y, drifts = load(bench, spec)
        d = build(det, params)
        t0 = time.perf_counter()
        sup = getattr(d, "supervised", False) or det == "DriftLens"
        alarms = d.run(X, y if sup else None, seed=int(spec["seed"]))
        out["runtime"] = time.perf_counter() - t0
        out["T"] = int(len(X))
        out["drifts"] = [int(v) for v in drifts]
        out["tol"] = B.TOL.get(bench, 1500)
        out["alarms"] = [int(a) for a in np.asarray(alarms)]
        for attr in ("b_", "gap_", "n_", "m_", "alpha_", "r_"):
            if hasattr(d, attr):
                v = getattr(d, attr)
                out[attr.rstrip("_")] = float(v) if v is not None else None
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-1500:]
    return out


def run(bench, label, det, params, workers, psi=None):
    path = os.path.join(RES, f"{bench}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["label"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"])))
    jobs = [(bench, s, label, det, params) for s in specs(bench)
            if (psi is None or s["psi"] == psi) and (label, s["stream"], s["kind"], str(s["psi"]), int(s["seed"])) not in done]
    print(f"[{bench}/{label}] {len(jobs)} jobs", flush=True)
    with Pool(workers, maxtasksperchild=20) as pool, open(path, "a", encoding="utf-8") as f:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                print("ERROR", label, r["stream"], r["kind"], r["error"], flush=True)


def table(bench, labels=None):
    import pandas as pd
    from deck.metrics import evaluate
    rows = []
    for line in open(os.path.join(RES, f"{bench}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or (labels and r["label"] not in labels):
            continue
        m = evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])
        rows.append(dict(label=r["label"], stream=r["stream"], kind=r["kind"], psi=r["psi"],
                         seed=r["seed"], runtime=r.get("runtime"), **m))
    return pd.DataFrame(rows).drop_duplicates(["label", "stream", "kind", "psi", "seed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "run", "show"])
    ap.add_argument("--bench", default="dev")
    ap.add_argument("--label", default=None)
    ap.add_argument("--det", default="DECK")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--psi", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "gen":
        os.makedirs(B.SS_DIR, exist_ok=True)
        for n in DEV:
            X, y = load_dev(n)
            print(n, X.shape, int(y.max()) + 1, "classes", flush=True)
        sp = [(n, k, psi, s) for n in DEV for k in B.KINDS for psi in B.PSIS for s in DEV_SEEDS]
        with Pool(a.workers) as pool:
            for _ in pool.imap_unordered(gen_one, sp):
                pass
        print("gen done")
        return
    if a.cmd == "run":
        run(a.bench, a.label, a.det, json.loads(a.params), a.workers, a.psi)
        return
    import pandas as pd
    pd.set_option("display.width", 250)
    df = table(a.bench)
    n = df.groupby("label").size()
    g = df.groupby("label").agg(f1=("f1", "mean"), prec=("precision", "mean"), rec=("recall", "mean"),
                                fa=("fa_per_1000", "mean"), delay=("median_delay", "median"), n=("f1", "size"))
    g = g.join(df.pivot_table(index="label", columns="psi", values="f1", aggfunc="mean").add_prefix("psi"))
    print(g.sort_values("f1", ascending=False).round(3))
    print(n.to_dict())


if __name__ == "__main__":
    main()
