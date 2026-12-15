"""Adopt the relevance screen of the unresolved regime (round 6; results/devloop/r6_deck_new.json) as
DECK in the result files of the paper.  Run once, from code/.

Why: on recorded-order streams whose burn-in correlogram has no cut-off, the test of the unresolved
regime rejected at almost every step, because such streams are never stationary, and the detector then
behaved as a timer (experiments/devnatwide.py: F1 0.488 against 0.446 for a data-blind clock on the
regime-2 development streams with wide gaps).  The screen was designed and selected on development
data alone (experiments/r6_effect.py, r6_rules.py, r6_select.py).  It can discard a rejection and never
adds one, so the false-alarm guarantee of the regime is unchanged.  Streams of the other two regimes are
not touched: their alarms are identical to those of the fifth look.

1. Copies every top-level record file of results/raw and results/tuned.json to results/archive_look5/.
2. tuned.json: "DECK" (alias "DECK3") is the final configuration; "DECK-v5" keeps the configuration
   of the fifth test look (the same detector without the screen).
3. Test benchmarks (usp, native and conf in tuned mode; ar in default mode): the old DECK records
   are relabelled "DECK-v5".  An ablation record is kept, with the new parameters, when its own run was
   outside the unresolved regime (field "branch" != 2), because the change cannot affect such a run;
   the other ablation records are dropped and rerun by experiments/run_r6.sh.
4. Studies (tradeoff, sens, enc): "DECK" becomes "DECK-v5" and "DECK@x" becomes "DECK-v5@x".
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

ARCH = os.path.join(B.RES, "archive_look5")
TESTS = [("usp", "tuned"), ("native", "tuned"), ("conf", "tuned"), ("ar", "default")]
ABL = {"DECK-u1", "DECK-2reg", "DECK-nostats", "DECK-1k", "DECK-iid", "DECK-pw", "DECK-single"}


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


def mode_params(det, tuned, mode):
    return B.tuned_params(det, tuned) if mode == "tuned" else B.common_target_params(det, tuned)


def main():
    if os.path.exists(os.path.join(ARCH, "DONE")):
        raise SystemExit("already finalized (results/archive_look5/DONE)")
    os.makedirs(os.path.join(ARCH, "raw"), exist_ok=True)
    for f in glob.glob(os.path.join(B.RAW, "*.jsonl")):
        if f.endswith("_r2.jsonl") or f.endswith("_r3.jsonl"):
            continue
        shutil.copy2(f, os.path.join(ARCH, "raw", os.path.basename(f)))
    for f in ("tuned.json", "summary_deck_tuning.json", "downstream_usp.csv"):
        if os.path.exists(os.path.join(B.RES, f)):
            shutil.copy2(os.path.join(B.RES, f), os.path.join(ARCH, f))

    old = json.load(open(os.path.join(B.RES, "tuned.json")))
    new = json.load(open(os.path.join(B.RES, "devloop", "r6_deck_new.json")))["DECK"]
    fin = dict(old)
    fin["DECK-v5"] = old["DECK"]
    fin["DECK"] = new
    fin["DECK3"] = new
    json.dump(fin, open(os.path.join(B.RES, "tuned.json"), "w"), indent=1, sort_keys=True)

    for b, m in TESTS:
        path = os.path.join(B.RAW, f"{b}__{m}.jsonl")
        out, kept, dropped, odd = [], 0, 0, 0
        for r in rows(path):
            if "error" in r:
                continue
            d = r["det"]
            if d == "DECK":
                r["det"] = "DECK-v5"
            elif d in ABL:
                if r["params"] != mode_params(d, old, m):
                    odd += 1          # not the configuration of the fifth look: rerun
                    continue
                if r.get("branch") is None or int(r["branch"]) == 2:
                    dropped += 1
                    continue
                r["params"] = mode_params(d, fin, m)
                r["cfg"] = B.cfg_id(r["params"])
                kept += 1
            out.append(r)
        write(path, out)
        print(f"{b}__{m}: {len(out)} records; ablations kept {kept} (outside the unresolved regime), "
              f"to rerun {dropped}, other configuration {odd}")

    for name in ("tradeoff__grid", "sens__grid", "enc__tuned"):
        path = os.path.join(B.RAW, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        keep = []
        for r in rows(path):
            d = r.get("det", "")
            if d == "DECK":
                r["det"] = "DECK-v5"
            elif d.startswith("DECK@"):
                r["det"] = "DECK-v5@" + d.split("@", 1)[1]
            keep.append(r)
        write(path, keep)
        print(f"{name}: {len(keep)} records, DECK relabelled DECK-v5")
    open(os.path.join(ARCH, "DONE"), "w").write("finalized\n")


if __name__ == "__main__":
    main()
