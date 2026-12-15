"""Development scoreboard of the frozen DECK3 against the stage-3 baselines (no test stream is read).

DECK3 records: results/devloop/r2_frozen.jsonl (the frozen configuration run on all 94 development
realizations by devloop.py, tag r2_frozen).  Baseline records: the configurations of
results/devloop/stage3_baselines.json taken from the stage-3 record pool (stage3b.records()).
For each development set the script prints mean F1 and false alarms per 1,000 samples, and the
Holm-corrected Wilcoxon signed-rank tests of DECK3 against the 14 baselines of the main comparison,
computed as in analyze.rank_table.

Usage (from code/):  python experiments/r2_board.py [--tag r2_frozen]
CPU parts: bookkeeping and the rank tests on arrays of at most 48 values.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import analyze as AN  # noqa: E402
from experiments import devloop as L  # noqa: E402
from experiments import stage3b as S3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r2_frozen")
    a = ap.parse_args()
    sel = json.load(open(os.path.join(L.OUT, "stage3_baselines.json")))
    A = S3.records()
    keep = [(A.det == d) & (A.params == json.dumps(p, sort_keys=True)) for d, p in sel.items()]
    base = A[np.logical_or.reduce(keep)].copy()
    D = pd.DataFrame(L._rows(os.path.join(L.OUT, f"{a.tag}.jsonl")))
    D["det"] = "DECK3"
    D["psi"] = D["psi"].astype(str)
    cols = ["det", "bench", "stream", "kind", "psi", "seed", "f1", "fa_per_1000"]
    df = pd.concat([base[cols], D[cols]], ignore_index=True)
    dets = ["DECK3"] + [d for d in L.MAIN14 if d in sel]
    for b in ("heldout", "dev2", "devnat"):
        g = df[(df.bench == b) & df.det.isin(dets + ["Clock"])]
        m = g.groupby("det").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
        m = m.sort_values("f1", ascending=False)
        print(f"\n== {b}")
        print(m.round(3).to_string())
        piv, avg_rank, _, tests = AN.rank_table(g[g.det.isin(dets)], "f1", proposed="DECK3")
        print(f"  {len(piv)} paired realizations; average rank: "
              + ", ".join(f"{k} {v:.2f}" for k, v in avg_rank.head(5).items()))
        if tests:
            better = [c for c, t in tests.items() if t["p_holm"] < 0.05 and t["wins"] > t["losses"]]
            worse = [c for c, t in tests.items() if t["p_holm"] < 0.05 and t["wins"] < t["losses"]]
            print(f"  DECK3 resolved better than {len(better)}, worse than {len(worse)}: {worse}")
            for c, t in sorted(tests.items(), key=lambda kv: kv[1]["p_holm"]):
                print(f"  vs {c:11s} W/T/L={t['wins']}/{t['ties']}/{t['losses']}  p_holm={t['p_holm']:.2e}")


if __name__ == "__main__":
    main()
