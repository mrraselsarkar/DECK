"""Compare devloop candidate tags with the reference detectors on one development set.
usage: python r7_cmp.py CODE_DIR BENCH tag1 [tag2 ...]   (CPU bookkeeping only)"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

code = sys.argv[1]
bench = sys.argv[2]
tags = sys.argv[3:]
sys.path.insert(0, code)
from experiments import devloop as L  # noqa: E402

K = ["stream", "kind", "psi", "seed"]
ref = L.reference([bench])
ref["psi"] = ref["psi"].astype(str)
refs = ["DECK", "Raw-MMD", "HDDM-A", "WB-MMD", "QT-EWMA"]
base = {d: ref[ref.det == d].set_index(K) for d in refs}
bt = os.environ.get("BASE")
if bt:
    b0 = pd.DataFrame(L._rows(os.path.join(L.OUT, f"{bt}.jsonl"), lambda r: r.get("bench") == bench))
    if not b0.empty:
        b0["psi"] = b0["psi"].astype(str)
        base["DECK"] = b0.set_index(K)
print(f"== {bench}: reference " + ", ".join(f"{d} {base[d].f1.mean():.3f} (n={len(base[d])})" for d in refs if len(base[d])))
for tag in tags:
    rows = L._rows(os.path.join(L.OUT, f"{tag}.jsonl"), lambda r: r.get("bench") == bench)
    c = pd.DataFrame(rows)
    if c.empty:
        print(tag, "no records")
        continue
    c["psi"] = c["psi"].astype(str)
    for params, g in c.groupby("params"):
        g = g.set_index(K)
        extra = {k: v for k, v in json.loads(params).items() if k not in ("arl0", "dep", "ld", "lag", "m0", "n0", "r_used", "ref_cur_ratio", "stats")}
        line = (f"{tag} n={len(g)} F1 {g.f1.mean():.3f} prec {g.precision.mean():.2f} rec {g.recall.mean():.2f} "
                f"alarms {int(g.n_alarms.sum())} det {int(g.detected.sum())}/{int(g.n_drifts.sum())} FA/1k {g.fa_per_1000.mean():.3f} "
                f"delay {g.median_delay.median():.0f}")
        for d in refs:
            b = base[d]
            j = g.index.intersection(b.index)
            if not len(j):
                continue
            dd = g.loc[j, "f1"] - b.loc[j, "f1"]
            try:
                p = stats.wilcoxon(dd).pvalue if (dd.abs() > 1e-12).any() else 1.0
            except ValueError:
                p = float("nan")
            line += f" | vs {d} {int((dd > 1e-9).sum())}/{int((dd.abs() <= 1e-9).sum())}/{int((dd < -1e-9).sum())} p={p:.3f}"
        print(line)
        print("   new settings:", extra)
        if bench.startswith("devreal"):
            bk = g.groupby("kind").f1.mean()
            print("   by kind:", "  ".join(f"{k} {v:.3f} (DECK {base['DECK'].groupby('kind').f1.mean().get(k, float('nan')):.3f}, "
                                            f"Raw {base['Raw-MMD'].groupby('kind').f1.mean().get(k, float('nan')):.3f})" for k, v in bk.items()))
            bs = g.groupby("stream").f1.mean()
            print("   by source:", "  ".join(f"{k} {v:.3f}" for k, v in bs.items()))
