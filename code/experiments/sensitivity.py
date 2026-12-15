"""Sensitivity of DECK to its secondary settings (reviewer comment 16):
pilot assignments P0 in {25, 50, 100, 200}, gap constant c_g in {1, 1.5, 2, 3}
and burn-in length in {300, 600, 2400} (default 1200), one at a time around the defaults, on
AR(1) streams (phi 0, 0.5, 0.9; null, mean and covariance; seeds 0-4) at
A = 20000.  Records go to results/raw/sens__grid.jsonl (bench.py format)."""
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import job, key_of, cfg_id, RAW, RES, common_target_params  # noqa: E402

# DECK's held-out configuration at the common target A = 20,000 (as in the AR(1) validity study)
BASE = common_target_params("DECK", json.load(open(os.path.join(RES, "tuned.json"))), 20000.0)
VARIANTS = ([{"n_pilot": p} for p in (25, 50, 200)] + [{"c_gap": c} for c in (1.0, 2.0, 3.0)]
            + [{"burnin": b} for b in (300, 600, 2400)] + [{}])

if __name__ == "__main__":
    path = os.path.join(RAW, "sens__grid.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add(key_of(r))
    jobs = []
    for v in VARIANTS:
        p = dict(BASE, **v)
        for phi in (0.0, 0.5, 0.9):
            for kind in ("null", "mean", "cov"):
                for s in range(5):
                    spec = dict(stream=f"AR{phi}", kind=kind, psi=phi, seed=s)
                    if ("DECK", cfg_id(p), spec["stream"], kind, str(phi), s) in done:
                        continue
                    jobs.append(("ar", spec, "DECK", p))
    print(len(jobs), "jobs", flush=True)
    with Pool(int(os.environ.get("NW", 8)), maxtasksperchild=20) as pool, open(path, "a", encoding="utf-8") as f:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", flush=True)
