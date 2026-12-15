"""Third tuning stage for every baseline (round 2 of the DECK redesign; no test stream is read).

Stage 1 ran each detector's full grid on the 32 held-out realizations, and stage 2 ran its five best
held-out configurations (results/stage2_configs.json) on the 48 dev2 realizations.  Stage 3 runs the
same five configurations on the 14 native-order development realizations (bench devnat, see dev.py;
records in results/devloop/devnat_top.jsonl).  Each baseline keeps the configuration with the highest
mean F1 over all 94 tuning realizations (ties: fewer false alarms per 1,000 samples), as in stage 2.
An optimum on a grid edge is extended by one step (ext_baselines_cfg.json), as in every stage.

Usage (from code/):  python experiments/stage3b.py   -> results/devloop/stage3_baselines.json
CPU parts: bookkeeping only.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B  # noqa: E402
from experiments import devloop as L  # noqa: E402


def records():
    rows = []
    for s, (b, mode) in L.REF_FILES.items():
        for r in L._rows(os.path.join(B.RAW, f"{b}__{mode}.jsonl")):
            r["bench"] = s
            rows.append(r)
    rows += L._rows(os.path.join(L.OUT, "devnat_top.jsonl"), lambda r: r.get("bench") == "devnat")
    # edge rule: one step beyond an edge optimum, on all 94 realizations (ext_baselines_cfg.json)
    rows += L._rows(os.path.join(L.OUT, "ext_baselines.jsonl"))
    A = pd.DataFrame(rows)
    A["psi"] = A["psi"].astype(str)
    return A.drop_duplicates(subset=["det", "params", "bench", "stream", "kind", "psi", "seed"])


def main():
    cfgs = json.load(open(os.path.join(B.RES, "stage2_configs.json")))
    ext_path = os.path.join(L.OUT, "ext_baselines_cfg.json")
    if os.path.exists(ext_path):
        for det, cl in json.load(open(ext_path)).items():
            cfgs[det] = list(cfgs.get(det, [])) + cl
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    A = records()
    n_all = sum(len(B.stream_specs(s)) for s in ("heldout", "dev2", "devnat"))
    out, lines = {}, []
    for det, cl in cfgs.items():
        if det.startswith("_") or det.startswith("DECK"):
            continue
        keys = {json.dumps(c, sort_keys=True) for c in cl}
        g = A[(A.det == det) & A.params.isin(keys)]
        s = g.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
        full = s[s.n == n_all]
        if full.empty:
            lines.append(f"{det}: incomplete ({int(s.n.max()) if len(s) else 0} of {n_all})")
            continue
        best = full.sort_values(["f1", "fa"], ascending=[False, True]).index[0]
        out[det] = json.loads(best)
        old = json.dumps(tuned.get(det, {}), sort_keys=True)
        tag = "same" if best == old else "CHANGED"
        lines.append(f"{det}: {tag} F1 {full.loc[best, 'f1']:.3f} FA {full.loc[best, 'fa']:.3f} {best}"
                     + ("" if tag == "same" else f"  (stage 2: {old})"))
    json.dump(out, open(os.path.join(L.OUT, "stage3_baselines.json"), "w"), indent=1, sort_keys=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
