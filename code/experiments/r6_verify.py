"""Checks of the sixth test look (experiments/finalize_r6.py, run_r6.sh).

1. identity: on every test benchmark, a realization that the fifth-look DECK ("DECK-v5") ran outside the
   unresolved regime must carry identical alarms under the final DECK, because the relevance screen
   acts in the unresolved regime alone.
2. spot (--spot N): N ablation records that finalize_r6.py kept from the fifth look (outside the
   unresolved regime) are run again from scratch with the final parameters and compared.
CPU parts: bookkeeping; the spot runs use the GPU as in bench.py.

Usage (from code/): python experiments/r6_verify.py [--spot 6]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402

TESTS = [("usp", "tuned"), ("native", "tuned"), ("conf", "tuned"), ("ar", "default")]
ABL = ["DECK-u1", "DECK-2reg", "DECK-nostats", "DECK-1k", "DECK-iid", "DECK-pw", "DECK-single"]


def key(r):
    return (r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def load(b, m):
    out = []
    for line in open(os.path.join(B.RAW, f"{b}__{m}.jsonl"), encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in r:
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", type=int, default=0)
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    bad = 0
    for b, m in TESTS:
        recs = load(b, m)
        new = {key(r): r for r in recs if r["det"] == "DECK"}
        old = {key(r): r for r in recs if r["det"] == "DECK-v5"}
        common = sorted(set(new) & set(old))
        reg2 = [k for k in common if int(old[k]["branch"]) == 2]
        same = sum(new[k]["alarms"] == old[k]["alarms"] for k in common if int(old[k]["branch"]) != 2)
        diff = len(common) - len(reg2) - same
        chg = sum(new[k]["alarms"] != old[k]["alarms"] for k in reg2)
        bad += diff
        print(f"{b:8s} realizations {len(common):4d}; outside the unresolved regime {len(common) - len(reg2):4d}: "
              f"identical {same}, different {diff}; unresolved regime {len(reg2)}: alarms changed in {chg}")
    print("IDENTITY OK" if bad == 0 else f"IDENTITY FAILED on {bad} realizations")
    if a.spot:
        rng = random.Random(6)
        pool = []
        for b, m in TESTS:
            for r in load(b, m):
                if r["det"] in ABL and r["det"] != "DECK-2reg" and r.get("branch") is not None \
                        and int(r["branch"]) != 2 and b in ("usp", "conf", "ar"):
                    pool.append((b, m, r))
        ok = 0
        picks = rng.sample(pool, min(a.spot, len(pool)))
        for b, m, r in picks:
            spec = dict(stream=r["stream"], kind=r["kind"], psi=r["psi"], seed=r["seed"])
            p = B.tuned_params(r["det"], tuned) if m == "tuned" else B.common_target_params(r["det"], tuned)
            out = B.job((b, spec, r["det"], p))
            same = out.get("alarms") == r["alarms"] and B.cfg_id(p) == r["cfg"]
            ok += same
            print(f"spot {b} {r['det']} {spec['stream']} {spec['kind']} {spec['psi']} {spec['seed']}: "
                  f"{'identical' if same else 'DIFFERENT'}")
        print(f"SPOT {'OK' if ok == len(picks) else 'FAILED'} ({ok}/{len(picks)})")


if __name__ == "__main__":
    main()
