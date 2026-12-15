"""Round 3: reselect the regime-2 configuration of DECK3 on all regime-2 development data.

Round 2 chose the regime-2 configuration on 12 realizations (dev2 4, devnat 8) and checked the AR(1)
development streams for false alarms alone.  Their drift realizations showed a loss of power at
phi = 0.95 (development F1 0.222 against 0.666 for DECK v2), so round 3 adds them to the selection.
The AR streams are scored as the AR protocol runs them, at the common target A = 20,000
(bench.common_target_params); dev2 and devnat at each candidate's own A.

Score of a candidate = mean of three set means (dev2, devnat, ardev drift realizations in regime 2), so
that no set dominates by its number of realizations; ties go to fewer false alarms.  The null AR
realizations of regime 2 give the false alarms per 1,000 samples at A = 20,000.
Records: results/devloop/r2_R2.jsonl (dev2, devnat) and results/devloop/r3_R2ar.jsonl (ardev).

Usage (from code/):  python experiments/r3_rank2.py [--top 15]
CPU parts: bookkeeping only.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import devloop as L  # noqa: E402
from experiments.r2_rank import short  # noqa: E402


def at_common(p, A=20000.0):
    q = copy.deepcopy(json.loads(p) if isinstance(p, str) else p)
    q["arl0"] = A
    for k in ("dep", "ld"):
        if isinstance(q.get(k), dict):
            q[k]["arl0"] = A
    return json.dumps(q, sort_keys=True)


def table():
    d = pd.DataFrame(L._rows(os.path.join(L.OUT, "r2_R2.jsonl")))
    d["params"] = d["params"].apply(lambda p: p if isinstance(p, str) else json.dumps(p, sort_keys=True))
    a = pd.DataFrame(L._rows(os.path.join(L.OUT, "r3_R2ar.jsonl")))
    a["params"] = a["params"].apply(lambda p: p if isinstance(p, str) else json.dumps(p, sort_keys=True))
    dr = a[a.kind != "null"].groupby("params").agg(ar=("f1", "mean"), n_ar=("f1", "size"))
    nu = a[a.kind == "null"].groupby("params").agg(ar_null_fa=("fa_per_1000", "mean"))
    per = d.pivot_table(index="params", columns="bench", values="f1", aggfunc="mean")
    fa = d.groupby("params").fa_per_1000.mean().rename("fa")
    out = per.join(fa)
    out["key20k"] = [at_common(p) for p in out.index]
    out = out.join(dr, on="key20k").join(nu, on="key20k")
    out["score"] = out[["dev2", "devnat", "ar"]].mean(axis=1, skipna=False)
    return out.sort_values(["score", "fa"], ascending=[False, True])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    t = table()
    print(f"{len(t)} regime-2 candidates; ardev drift realizations per candidate: "
          f"{int(t.n_ar.max()) if t.n_ar.notna().any() else 0}")
    for p, v in t.head(a.top).iterrows():
        print(f"  score {v.score:.3f} | dev2 {v.dev2:.3f} devnat {v.devnat:.3f} ardev {v.ar:.3f} "
              f"(null FA {v.ar_null_fa:.3f}) | {short(p, 2)}")


if __name__ == "__main__":
    main()
