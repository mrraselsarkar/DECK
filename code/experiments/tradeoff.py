"""Power versus false-alarm trade-off (reviewer comment 4).

Every detector with a run-length parameter is run at targets
A in {2000, 5000, 20000, 100000} on AR(1) streams (phi 0, 0.5, 0.9; null,
mean and covariance drifts; seeds 0-4).  Records use the bench.py format and
go to results/raw/tradeoff.jsonl (resumable).
"""
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.bench import job, key_of, cfg_id, RAW, RES, common_target_params  # noqa: E402

DETS = ["DECK", "Raw-MMD", "WB-MMD", "Scan-B", "NEWMA", "CTM", "QT-EWMA", "QuantTree", "EI-kMeans"]
AS = [2000.0, 5000.0, 20000.0, 100000.0]
PHIS = [0.0, 0.5, 0.9]
SEEDS = range(5)

if __name__ == "__main__":
    path = os.path.join(RAW, "tradeoff__grid.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add(key_of(r))
    tuned = json.load(open(os.path.join(RES, "tuned.json")))
    jobs = []
    for det in DETS:
        for A in AS:
            p = common_target_params(det, tuned, A)   # held-out configuration at target A
            for phi in PHIS:
                for kind in ["null", "mean", "cov"]:
                    for s in SEEDS:
                        spec = dict(stream=f"AR{phi}", kind=kind, psi=phi, seed=s)
                        if (det, cfg_id(p), spec["stream"], kind, str(phi), s) in done:
                            continue
                        jobs.append(("ar", spec, det, p))
    print(len(jobs), "jobs", flush=True)
    with Pool(int(os.environ.get("NW", 8)), maxtasksperchild=20) as pool, open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                print("ERROR", r["det"], r.get("error"), flush=True)
    print("done", flush=True)
