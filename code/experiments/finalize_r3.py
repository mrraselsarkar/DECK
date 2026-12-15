"""Adopt the round-3 detector as DECK in the result files of the paper (run once, from code/).

1. Copies every top-level record file of results/raw and results/tuned.json to results/archive_v2_final/,
   so the two-regime state of the paper stays reproducible.
2. Writes results/tuned.json from results/tuned_r3.json: "DECK" (and its alias "DECK3") is the round-3
   configuration, "DECK-v2" the two-regime configuration the paper reports as the previous design.
3. Test benchmarks (usp and native in tuned mode; ar in default mode): the new record file holds the
   round-2 records of the baselines (raw/<bench>__<mode>_r2.jsonl, stage-3 configurations), the round-3
   records of DECK3 relabelled "DECK", the old DECK relabelled "DECK-v2", and DECK-v1.  The ablations of
   the two-regime detector are dropped (still in the archive); bench.py reruns the ablations, which are
   now defined on DECK (experiments/bench.py build).
4. Studies run with the old DECK (tradeoff, sens, enc, heldout grid, dev2 top): "DECK" becomes "DECK-v2"
   ("DECK@x" becomes "DECK-v2@x").  In the trade-off file the records of baselines whose configuration
   changed in stage 3 are archived, so the rerun replaces them.
Relabelling keeps the parameters, so every cfg id stays valid.
CPU parts: bookkeeping only.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402

ARCH = os.path.join(B.RES, "archive_v2_final")
TESTS = [("usp", "tuned"), ("native", "tuned"), ("ar", "default")]
OLD_ABL = {"DECK-iid", "DECK-pw", "DECK-1k", "DECK-single", "DECK-one", "DECK-switch", "DECK3"}
AS = [2000.0, 5000.0, 20000.0, 100000.0]


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def write(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def main():
    if os.path.exists(os.path.join(ARCH, "DONE")):
        raise SystemExit("already finalized (results/archive_v2_final/DONE)")
    os.makedirs(os.path.join(ARCH, "raw"), exist_ok=True)
    for f in glob.glob(os.path.join(B.RAW, "*.jsonl")):
        if f.endswith("_r2.jsonl") or f.endswith("_r3.jsonl"):
            continue
        shutil.copy2(f, os.path.join(ARCH, "raw", os.path.basename(f)))
    shutil.copy2(os.path.join(B.RES, "tuned.json"), os.path.join(ARCH, "tuned.json"))

    old = json.load(open(os.path.join(B.RES, "tuned.json")))
    fin = json.load(open(os.path.join(B.RES, "tuned_r3.json")))
    fin["DECK-v2"] = old["DECK"]
    fin["DECK"] = fin["DECK3"]
    json.dump(fin, open(os.path.join(B.RES, "tuned.json"), "w"), indent=1, sort_keys=True)

    for b, m in TESTS:
        base = rows(os.path.join(B.RAW, f"{b}__{m}_r2.jsonl"))
        new = rows(os.path.join(B.RAW, f"{b}__{m}_r3.jsonl"))
        out = []
        for r in base:
            if "error" in r or r["det"] in OLD_ABL:
                continue
            if r["det"] == "DECK":
                r["det"] = "DECK-v2"
            out.append(r)
        for r in new:
            if "error" not in r and r["det"] == "DECK3":
                r["det"] = "DECK"
                out.append(r)
        write(os.path.join(B.RAW, f"{b}__{m}.jsonl"), out)
        print(f"{b}__{m}: {len(out)} records")

    for name in ("tradeoff__grid", "sens__grid", "enc__tuned", "heldout__grid", "dev2__top"):
        path = os.path.join(B.RAW, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        recs, keep, moved = rows(path), [], 0
        for r in recs:
            d = r.get("det", "")
            if d == "DECK":
                r["det"] = "DECK-v2"
            elif d.startswith("DECK@"):
                r["det"] = "DECK-v2@" + d.split("@", 1)[1]
            elif name == "tradeoff__grid" and not d.startswith("DECK"):
                ok = {B.cfg_id(B.common_target_params(d, fin, A)) for A in AS}
                if r.get("cfg") not in ok:
                    moved += 1
                    continue
            keep.append(r)
        write(path, keep)
        print(f"{name}: {len(keep)} records kept, {moved} baseline records of old configurations archived")
    open(os.path.join(ARCH, "DONE"), "w").write("finalized\n")


if __name__ == "__main__":
    main()
