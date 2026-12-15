"""Prepare the round-2 test campaign (run once, after every round-2 choice was frozen on development data).

1. results/tuned_r2.json = results/tuned.json with the stage-3 baseline configurations
   (results/devloop/stage3_baselines.json) and the frozen DECK3 configuration
   (results/devloop/r2/deck3_frozen.json).  DECK keeps its v2 configuration as a reference.
2. raw/<bench>__<mode>_r2.jsonl is seeded with the v2 test records of every detector whose round-2
   configuration equals its v2 configuration on that benchmark (same configuration, same streams and
   seeds, so the run would repeat them).  bench.py run --tuned results/tuned_r2.json --label r2 then
   runs the remaining detectors alone.
The v2 record files are left untouched (a copy is kept in results/archive_v2_test/).

Usage (from code/):  python experiments/r2_seed.py
CPU parts: bookkeeping only.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402

TESTS = [("usp", "tuned"), ("native", "tuned"), ("ar", "default")]


def params_for(det, mode, tuned):
    return B.tuned_params(det, tuned) if mode == "tuned" else B.common_target_params(det, tuned)


def main():
    arch = os.path.join(B.RES, "archive_v2_test")
    os.makedirs(arch, exist_ok=True)
    for b, m in TESTS:
        src = os.path.join(B.RAW, f"{b}__{m}.jsonl")
        dst = os.path.join(arch, f"{b}__{m}.jsonl")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    v2 = json.load(open(os.path.join(B.RES, "tuned.json")))
    r2 = json.loads(json.dumps(v2))
    r2.update(json.load(open(os.path.join(B.RES, "devloop", "stage3_baselines.json"))))
    r2["DECK3"] = json.load(open(os.path.join(B.RES, "devloop", "r2", "deck3_frozen.json")))
    out = os.path.join(B.RES, "tuned_r2.json")
    if os.path.exists(out):
        assert json.load(open(out)) == r2, "tuned_r2.json exists and differs; refusing to overwrite"
    json.dump(r2, open(out, "w"), indent=1, sort_keys=True)
    for b, m in TESTS:
        path = os.path.join(B.RAW, f"{b}__{m}_r2.jsonl")
        if os.path.exists(path):
            print(f"{path} exists; left as is")
            continue
        recs = [json.loads(line) for line in open(os.path.join(B.RAW, f"{b}__{m}.jsonl"), encoding="utf-8")]
        dets = sorted({r["det"] for r in recs if "error" not in r})
        same, rerun = [], []
        for d in dets:
            c2 = B.cfg_id(params_for(d, m, v2))
            cr = B.cfg_id(params_for(d, m, r2))
            (same if c2 == cr else rerun).append(d)
        keep = [r for r in recs if "error" not in r and r["det"] in same
                and r["cfg"] == B.cfg_id(params_for(r["det"], m, r2))]
        with open(path, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"{b}/{m}: copied {len(keep)} records of {len(same)} unchanged detectors; "
              f"to run: {rerun + ['DECK3']}")


if __name__ == "__main__":
    main()
