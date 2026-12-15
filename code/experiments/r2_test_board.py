"""Round-2 test scoreboard: DECK3 against the 14 main baselines on the four test benchmarks.

Reads raw/<bench>__<mode>_r2.jsonl (written by bench.py run --tuned results/tuned_r2.json --label r2 and
seeded by r2_seed.py).  For usp and native it prints mean F1, false alarms per 1,000 samples, the
average F1 rank among DECK3 and the 14 baselines (DECK v2 and Clock shown for reference only), and the
Holm-corrected Wilcoxon tests of DECK3 against each baseline (analyze.rank_table).  For ar it prints null
false alarms per 1,000 samples by phi and F1 on the mean and covariance drifts.

Usage (from code/):  python experiments/r2_test_board.py [--label r2] > results/r2_test_board.txt
CPU parts: bookkeeping and rank tests on small arrays.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import analyze as AN  # noqa: E402
from experiments.devloop import MAIN14  # noqa: E402

pd.set_option("display.width", 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="r2")
    ap.add_argument("--proposed", default="DECK3")
    ap.add_argument("--prop-label", default=None,
                    help="read the proposed detector from the files of this label (e.g. r3)")
    a = ap.parse_args()
    P = a.proposed

    def get(bench, mode):
        df = AN.load(bench, f"{mode}_{a.label}")
        if a.prop_label:
            pr = AN.load(bench, f"{mode}_{a.prop_label}")
            df = pd.concat([df[df.det != P], pr[pr.det == P]], ignore_index=True)
        df["psi"] = df["psi"].astype(object).where(df["psi"].notna(), -1.0)
        return df
    tally = {}
    for b in ("usp", "native"):
        df = get(b, "tuned")
        dets = [P] + MAIN14
        miss = [d for d in dets if d not in set(df.det)]
        print(f"\n== {b}  ({len(df[df.det == P])} DECK3 runs; missing: {miss})")
        s = AN.summary(df[df.det.isin(dets + ["DECK", "Clock"])])
        print(s[["f1", "precision", "recall", "delay", "fa", "runs"]].sort_values("f1", ascending=False)
              .round(3).to_string())
        sub = df[df.det.isin(dets)].dropna(subset=["f1"])
        piv, avg_rank, fr, tests = AN.rank_table(sub, "f1", proposed=P)
        print(f"  {len(piv)} paired conditions; average rank: "
              + ", ".join(f"{k} {v:.2f}" for k, v in avg_rank.head(6).items()))
        better = sorted(c for c, t in tests.items() if t["p_holm"] < 0.05 and t["wins"] > t["losses"])
        worse = sorted(c for c, t in tests.items() if t["p_holm"] < 0.05 and t["wins"] < t["losses"])
        tally[b] = (len(better), len(tests) - len(better) - len(worse), len(worse))
        print(f"  {P}: better than {len(better)}, no difference detected {tally[b][1]}, worse than {len(worse)} {worse}")
        for c, t in sorted(tests.items(), key=lambda kv: kv[1]["p_holm"]):
            print(f"    vs {c:11s} W/T/L={t['wins']}/{t['ties']}/{t['losses']}  p_holm={t['p_holm']:.2e}")
        if "DECK" in set(df.det):
            pv, _, _, tv = AN.rank_table(df[df.det.isin([P, "DECK"])].dropna(subset=["f1"]), "f1", proposed=P)
            t = tv["DECK"]
            print(f"  {P} vs DECK v2: W/T/L={t['wins']}/{t['ties']}/{t['losses']}  p={t['p']:.2e}")
    tot = [sum(v[i] for v in tally.values()) for i in range(3)]
    print(f"\nPairwise over the three benchmarks: better {tot[0]}, no difference {tot[1]}, worse {tot[2]} "
          f"of {sum(tot)}")
    ar = get("ar", "default")
    ar = ar[ar.det.isin([P, "DECK"] + MAIN14)]
    print("\n== ar: null false alarms per 1,000 samples by phi (nominal 0.05 at A = 20,000)")
    print(ar[ar.kind == "null"].groupby(["det", "psi"]).fa_per_1000.mean().unstack().round(3).to_string())
    print("\n== ar: F1 on mean and covariance drifts")
    dr = ar[ar.kind != "null"]
    print(dr.groupby(["det", "kind"]).f1.mean().unstack().assign(all=dr.groupby("det").f1.mean())
          .sort_values("all", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
