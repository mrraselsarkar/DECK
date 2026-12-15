"""Null false-alarm check on extra AR(1) development streams (round 2 of the DECK redesign).

The five ardev seeds (50-54) give about five expected false alarms per phi at A = 20,000, too few to
judge a count of eight.  This script runs a detector on further null AR(1) streams generated exactly as
bench.load_stream does for 'ardev', with seeds 60-99.  Their generator seeds (7000 + 100 seed + ...)
cannot coincide with those of the AR test streams (seeds 0-9), so no test stream is read.

Usage (from code/):
  python experiments/null_check.py --det DECK3 --params @../results/devloop/r2/deck3_ardev.json \
      --phis 0.0,0.95 --seeds 60-99 --workers 4 --tag deck3
Output: results/devloop/r2/nullcheck.jsonl (one record per stream; skip-if-done).
CPU parts: stream generation and bookkeeping; the detectors run on the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402

OUT = os.path.join(B.RES, "devloop", "r2", "nullcheck.jsonl")


def _load(arg):
    if arg.startswith("@"):
        v = json.load(open(arg[1:]))
    else:
        v = json.loads(arg)
    return v[0] if isinstance(v, list) else v


def _done():
    keys = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" not in r:
                keys.add((r["tag"], r["psi"], r["seed"]))
    return keys


def _job(a):
    tag, det, params, phi, seed = a
    spec = dict(stream=f"AR{phi}", kind="null", psi=phi, seed=seed)
    r = B.job(("ardev", spec, det, params))
    r["tag"] = tag
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--phis", default="0.0")
    ap.add_argument("--seeds", default="60-99")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    params = _load(a.params)
    lo, hi = (int(v) for v in a.seeds.split("-"))
    assert lo >= 60, "seeds below 60 overlap the ardev set"
    phis = [float(v) for v in a.phis.split(",")]
    done = _done()
    jobs = [(a.tag, a.det, params, p, s) for p in phis for s in range(lo, hi + 1)
            if (a.tag, p, s) not in done]
    print(f"{a.tag}: {len(jobs)} jobs", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with Pool(a.workers) as pool, open(OUT, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"{a.tag}: done", flush=True)


if __name__ == "__main__":
    main()
