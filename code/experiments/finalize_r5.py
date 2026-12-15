"""Adopt the corrected DECK (genuine level and a used part of three gap lengths in the dependent
regimes; results/tuned_r5.json) as DECK in the result files of the paper.  Run once, from code/.

Why: the configuration of the fourth test look ran the dependent regimes at a target of 2,000, which
put the per-test level at its cap of 0.5.  On the development streams that detector raised an alarm at
the first test after a restart in 69% of its restarts, and a data-blind timer with its period scored
0.752 against 0.818 (results/devloop, experiments/r5_board.py).  The corrected configuration was fixed
on development data and by rule, then scored once on the confirmation benchmark (bench "conf").

1. Copies every top-level record file of results/raw and results/tuned.json to results/archive_look4/.
2. tuned.json: "DECK" (alias "DECK3") is the corrected configuration; "DECK-v3" keeps the
   configuration of the fourth test look.
3. Test benchmarks (usp and native in tuned mode; ar in default mode): the old DECK records are
   relabelled "DECK-v3"; the ablations, which were defined on the old DECK, are dropped (still in
   the archive) and rerun by experiments/run_r5.sh on the corrected DECK.
4. Studies (tradeoff, sens, enc): "DECK" becomes "DECK-v3" and "DECK@x" becomes "DECK-v3@x".
5. conf: the fourth-look DECK records of results/devloop/r5_conf_frozen.jsonl join the record file as
   "DECK-v3".
Relabelling keeps the parameters, so every cfg id stays valid.  CPU parts: bookkeeping only.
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

ARCH = os.path.join(B.RES, "archive_look4")
TESTS = [("usp", "tuned"), ("native", "tuned"), ("ar", "default")]
OLD_ABL = {"DECK-2reg", "DECK-nostats", "DECK-1k", "DECK-iid", "DECK-pw", "DECK-single"}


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
        raise SystemExit("already finalized (results/archive_look4/DONE)")
    os.makedirs(os.path.join(ARCH, "raw"), exist_ok=True)
    for f in glob.glob(os.path.join(B.RAW, "*.jsonl")):
        if f.endswith("_r2.jsonl") or f.endswith("_r3.jsonl"):
            continue
        shutil.copy2(f, os.path.join(ARCH, "raw", os.path.basename(f)))
    for f in ("tuned.json", "summary_deck_tuning.json"):
        if os.path.exists(os.path.join(B.RES, f)):
            shutil.copy2(os.path.join(B.RES, f), os.path.join(ARCH, f))

    old = json.load(open(os.path.join(B.RES, "tuned.json")))
    fin = json.load(open(os.path.join(B.RES, "tuned_r5.json")))
    fin["DECK-v3"] = old["DECK"]
    fin["DECK3"] = fin["DECK"]
    json.dump(fin, open(os.path.join(B.RES, "tuned.json"), "w"), indent=1, sort_keys=True)

    for b, m in TESTS:
        path = os.path.join(B.RAW, f"{b}__{m}.jsonl")
        out, dropped = [], 0
        for r in rows(path):
            if "error" in r:
                continue
            if r["det"] in OLD_ABL:
                dropped += 1
                continue
            if r["det"] == "DECK":
                r["det"] = "DECK-v3"
            out.append(r)
        write(path, out)
        print(f"{b}__{m}: {len(out)} records kept, {dropped} ablation records of the old DECK archived")

    for name in ("tradeoff__grid", "sens__grid", "enc__tuned"):
        path = os.path.join(B.RAW, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        keep = []
        for r in rows(path):
            d = r.get("det", "")
            if d == "DECK":
                r["det"] = "DECK-v3"
            elif d.startswith("DECK@"):
                r["det"] = "DECK-v3@" + d.split("@", 1)[1]
            keep.append(r)
        write(path, keep)
        print(f"{name}: {len(keep)} records, DECK relabelled DECK-v3")

    path = os.path.join(B.RAW, "conf__tuned.jsonl")
    recs = [r for r in rows(path) if "error" not in r]
    add = 0
    for r in rows(os.path.join(B.RES, "devloop", "r5_conf_frozen.jsonl")):
        if "error" not in r and r.get("bench") == "conf":
            r = dict(r, det="DECK-v3")
            recs.append(r)
            add += 1
    write(path, recs)
    print(f"conf__tuned: {len(recs)} records ({add} fourth-look DECK records added as DECK-v3)")
    open(os.path.join(ARCH, "DONE"), "w").write("finalized\n")


if __name__ == "__main__":
    main()
