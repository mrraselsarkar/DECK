"""Summary of the per-regime tuning of DECK (rounds 2 and 3 of the redesign; no test stream is read).

Each burn-in regime has its own configuration: Theta_0 (g = 0), Theta_1 (g > 0, resolved correlogram)
and Theta_2 (g > 0, unresolved correlogram).  A regime's candidates ran on the development
realizations that fall in that regime (results/devloop/regimes3.json).  Selection rule:
  Theta_0, Theta_1: highest mean F1 over the regime's realizations (ties: fewer false alarms);
  Theta_2: highest mean of the three set means over dev2, devnat and the AR(1) drift realizations
           (experiments/r3_rank2.py; the AR streams at the common target A = 20,000).
Records: results/devloop/r2_R{0,1,2}.jsonl, r3_R0.jsonl, r3_R0rel.jsonl, r3_R2ar.jsonl and
r3_frozen.jsonl (the frozen design on all 94 tuning realizations).

Usage (from code/):  python experiments/deck_tuning.py  -> results/summary_deck_tuning.json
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
from experiments.r3_rank2 import table as rank2_table  # noqa: E402

FILES = {0: ["r2_R0", "r3_R0", "r3_R0rel"], 1: ["r2_R1"], 2: ["r2_R2"]}
SUB = {1: "dep", 2: "ld"}


def _canon(p, reg):
    q = json.loads(p) if isinstance(p, str) else p
    if reg == 0:
        q = {k: v for k, v in q.items() if k not in ("dep", "ld")}
    else:
        q = dict(q[SUB[reg]])
    q.setdefault("lag", None)
    q.setdefault("stats", "")
    q.setdefault("rel", 0.0)
    q.pop("grow", None)
    q.pop("run_rule", None)
    return json.dumps(q, sort_keys=True)


def rows(reg):
    out = []
    for tag in FILES[reg]:
        for r in L._rows(os.path.join(L.OUT, f"{tag}.jsonl")):
            r["sub"] = _canon(r["params"], reg)
            out.append(r)
    df = pd.DataFrame(out)
    df["psi"] = df["psi"].astype(str)
    return df.drop_duplicates(subset=["sub", "bench", "stream", "kind", "psi", "seed"])


def main():
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))["DECK"]
    reg_of = json.load(open(os.path.join(L.OUT, "regimes3.json")))
    res = {"regimes": {}}
    for reg in (0, 1, 2):
        df = rows(reg)
        sel = _canon(tuned, reg)
        g = df.groupby("sub").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
        n_full = int(g.n.max())
        g = g[g.n == n_full].sort_values(["f1", "fa"], ascending=[False, True])
        per = df[df["sub"] == sel].groupby("bench").f1.mean().round(4).to_dict()
        vals = {}
        for s in g.index:
            for k, v in json.loads(s).items():
                vals.setdefault(k, set()).add(json.dumps(v))
        ent = dict(n_candidates=int(len(set(df["sub"]))), n_realizations=n_full,
                   realizations={b: int(v) for b, v in df[df["sub"] == sel].groupby("bench").size().items()},
                   selected=json.loads(sel), f1=float(g.loc[sel, "f1"]) if sel in g.index else None,
                   fa=float(g.loc[sel, "fa"]) if sel in g.index else None, per_set=per,
                   place=int(list(g.index).index(sel) + 1) if sel in g.index else None,
                   best_f1=float(g.f1.iloc[0]), values={k: sorted(v) for k, v in vals.items()})
        if reg == 2:
            t = rank2_table()
            t["sub"] = [_canon(p, 2) for p in t.index]
            row = t[t["sub"] == sel].iloc[0]
            ent.update(score=float(row.score), dev2=float(row.dev2), devnat=float(row.devnat),
                       ardev=float(row.ar), ardev_null_fa=float(row.ar_null_fa), n_ardev=int(row.n_ar),
                       n_scored=int(t.score.notna().sum()),
                       place_score=int(list(t["sub"]).index(sel) + 1), best_score=float(t.score.iloc[0]))
            ar = pd.DataFrame(L._rows(os.path.join(L.OUT, "r3_R2ar.jsonl")))
            ent["n_candidates_ar"] = int(ar["params"].astype(str).nunique())
        res["regimes"][reg] = ent
    fz = pd.DataFrame(L._rows(os.path.join(L.OUT, "r3_frozen.jsonl")))
    res["frozen"] = dict(per_set=fz.groupby("bench").f1.mean().round(4).to_dict(),
                         fa=fz.groupby("bench").fa_per_1000.mean().round(4).to_dict(),
                         pooled=float(fz.f1.mean()), n=int(len(fz)))
    counts = {}
    for k, r in reg_of.items():
        b = k.split("|")[0]
        counts.setdefault(b, {0: 0, 1: 0, 2: 0})[r] += 1
    res["regime_counts"] = counts
    json.dump(res, open(os.path.join(B.RES, "summary_deck_tuning.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
