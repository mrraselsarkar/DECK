"""Keep, in each result file of the test benchmarks, only the records whose configuration equals the
current tuned configuration of their detector (results/tuned.json); move the others to
results/raw/archive_stage1/.  Records of DECK whose configuration equals the configuration now
selected for the ablation DECK-one are relabelled DECK-one, because DECK without the ``dep`` option
runs the same code.  Run from code/ after experiments/stage2.py tune; the campaign then reruns
exactly the detectors whose configuration changed (bench.py skips finished records).
"""
from __future__ import annotations

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402

FILES = {"usp__tuned": "tuned", "native__tuned": "tuned",
         "ar__default": "default", "enc__tuned": "tuned"}


def expected(det, mode, tuned):
    p = B.tuned_params(det, tuned) if mode == "tuned" else B.common_target_params(det, tuned)
    if det.startswith("DECK@") and mode == "tuned":
        p = B.tuned_params("DECK", tuned)
    return B.cfg_id(p)


def main(dry: bool = False, arch_name: str = "archive_stage1"):
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    # a later prune passes its own archive name, so it never overwrites the copies of an earlier one
    arch = os.path.join(B.RAW, arch_name)
    os.makedirs(arch, exist_ok=True)
    one = tuned.get("DECK-one")
    for name, mode in FILES.items():
        path = os.path.join(B.RAW, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        keep, drop, relab = [], [], 0
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if one is not None and r["det"] == "DECK":
                p1 = one if mode == "tuned" else B.common_target_params("DECK-one", tuned)
                if r["cfg"] == B.cfg_id(p1):
                    r = dict(r, det="DECK-one")
                    relab += 1
            if r["det"] in tuned or r["det"].startswith("DECK") or r["det"] == "Clock":
                ok = r["cfg"] == expected(r["det"], mode, tuned)
            else:
                ok = True
            (keep if ok else drop).append(json.dumps(r))
        print(f"{name}: keep {len(keep)}, archive {len(drop)}, relabelled DECK-one {relab}")
        if dry:
            continue
        shutil.copy(path, os.path.join(arch, f"{name}.jsonl"))
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(s + "\n" for s in keep))
        if drop:
            with open(os.path.join(arch, f"{name}__dropped.jsonl"), "w", encoding="utf-8") as f:
                f.write("".join(s + "\n" for s in drop))


if __name__ == "__main__":
    names = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--arch=")]
    main(dry="--dry" in sys.argv, arch_name=names[0] if names else "archive_stage1")
