"""Turn raw alarm files into metrics, tuned configurations and tables.

Ranking protocol (stated in the paper):
* a "condition" is one stream realisation (stream, drift kind, psi/phi, seed);
* within each condition the detectors are ranked by F1 (rank 1 = best), ties
  receive the average of the tied ranks (scipy.stats.rankdata 'average');
* the average rank is the mean over conditions;
* Friedman's test is applied to the condition x detector rank matrix and the
  proposed method is compared with every baseline by a two-sided Wilcoxon
  signed-rank test on the paired per-condition F1 values, with Holm's
  correction across baselines (Benavoli et al., 2016).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate, null_summary  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
RAW = os.path.join(RES, "raw")


def load(bench: str, mode: str, tol: int | None = None) -> pd.DataFrame:
    rows = []
    path = os.path.join(RAW, f"{bench}__{mode}.jsonl")
    seen = set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or r.get("skipped"):
            continue
        k = (r["det"], r["cfg"], r["stream"], r["kind"], str(r["psi"]), r["seed"])
        if k in seen:
            continue
        seen.add(k)
        t = tol if tol is not None else r["tol"]
        if r["drifts"]:
            m = evaluate(r["alarms"], r["drifts"], r["T"], t)
        else:
            m = null_summary(r["alarms"], r["T"])
        rows.append(dict(det=r["det"], cfg=r["cfg"], params=json.dumps(r["params"], sort_keys=True),
                         stream=r["stream"], kind=r["kind"], psi=r["psi"], seed=r["seed"],
                         runtime=r.get("runtime", np.nan), T=r["T"],
                         b=r.get("b"), gap=r.get("gap"), n=r.get("n"), m=r.get("m"),
                         alpha=r.get("alpha"), q_hat=r.get("q_hat"), theta_hat=r.get("theta_hat"),
                         branch=r.get("branch"), **m))
    return pd.DataFrame(rows)


def tune(dets=None):
    """Pick, for every detector, the configuration with the highest mean F1
    over all held-out runs (ties broken by fewer false alarms)."""
    df = load("heldout", "grid")
    best = {}
    report = []
    for det, g in df.groupby("det"):
        if det == "DECK":
            best[det], rows = tune_branches(g)
            report += rows
            # ablation DECK-one: the single configuration with the highest mean F1 over all runs
            s1 = _best(g)
            best["DECK-one"] = json.loads(s1.index[0])
            report.append(("DECK-one", s1.index[0], float(s1.iloc[0]["f1"]), float(s1.iloc[0]["fa"]),
                           int(s1.iloc[0]["n"])))
            continue
        s = g.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
        s = s[s.n == s.n.max()]          # a configuration is eligible once all its held-out runs exist
        s = s.sort_values(["f1", "fa"], ascending=[False, True])
        best[det] = json.loads(s.index[0])
        report.append((det, s.index[0], float(s.iloc[0]["f1"]), float(s.iloc[0]["fa"]), int(s.iloc[0]["n"])))
    json.dump(best, open(os.path.join(RES, "tuned.json"), "w"), indent=1)
    with open(os.path.join(RES, "tuning_report.txt"), "w") as f:
        for r in report:
            f.write(f"{r[0]:12s} F1={r[2]:.3f} FA/1000={r[3]:.3f} runs={r[4]}  {r[1]}\n")
    print(open(os.path.join(RES, "tuning_report.txt")).read())
    return best


def rank_table(df: pd.DataFrame, metric: str = "f1", proposed: str = "DECK"):
    cond = ["stream", "kind", "psi", "seed"]
    piv = df.pivot_table(index=cond, columns="det", values=metric, aggfunc="mean")
    piv = piv.dropna(axis=0, how="any")
    ranks = piv.apply(lambda r: pd.Series(stats.rankdata(-r.values, method="average"), index=r.index), axis=1)
    avg_rank = ranks.mean().sort_values()
    fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns]) if piv.shape[1] > 2 else None
    tests = {}
    if proposed in piv.columns:
        pv = {}
        for c in piv.columns:
            if c == proposed:
                continue
            diff = piv[proposed] - piv[c]
            if np.allclose(diff, 0):
                pv[c] = 1.0
            else:
                pv[c] = stats.wilcoxon(piv[proposed], piv[c], zero_method="zsplit").pvalue
        # Holm
        order = sorted(pv, key=pv.get)
        k = len(order)
        adj, run = {}, 0.0
        for i, c in enumerate(order):
            run = max(run, min(1.0, (k - i) * pv[c]))
            adj[c] = run
        for c in pv:
            tie = np.isclose(piv[proposed], piv[c])  # scores equal up to rounding error count as ties alone
            tests[c] = dict(p=pv[c], p_holm=adj[c],
                            wins=int(((piv[proposed] > piv[c]) & ~tie).sum()),
                            ties=int(tie.sum()),
                            losses=int(((piv[proposed] < piv[c]) & ~tie).sum()))
    return piv, avg_rank, fr, tests


def _best(g):
    s = g.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
    s = s[s.n == s.n.max()]
    return s.sort_values(["f1", "fa"], ascending=[False, True])


def tune_branches(g):
    """DECK: one configuration per burn-in branch.  Branch 0 holds the held-out runs whose
    burn-in showed no serial dependence (gap g = 0), branch 1 the others; each branch takes the
    configuration with the highest mean F1 over its own runs.  The branch-1 configuration is
    stored as the ``dep`` overrides of the branch-0 configuration."""
    g = g.assign(branch=(g["gap"].fillna(0) > 0).astype(int))
    s0, s1 = _best(g[g.branch == 0]), _best(g[g.branch == 1])
    th0, th1 = json.loads(s0.index[0]), json.loads(s1.index[0])
    dep = {"arl0": th1["arl0"], "n0": th1["n0"], "m0": th1["m0"],
           "ref_cur_ratio": th1.get("ref_cur_ratio", 5), "grow": th1.get("grow", 0)}
    cfg = dict(th0, dep=dep)
    n0r, n1r = int(s0.iloc[0]["n"]), int(s1.iloc[0]["n"])
    f1 = (s0.iloc[0]["f1"] * n0r + s1.iloc[0]["f1"] * n1r) / (n0r + n1r)
    fa = (s0.iloc[0]["fa"] * n0r + s1.iloc[0]["fa"] * n1r) / (n0r + n1r)
    rows = [("DECK", json.dumps(cfg, sort_keys=True), float(f1), float(fa), n0r + n1r),
            ("DECK|g=0", s0.index[0], float(s0.iloc[0]["f1"]), float(s0.iloc[0]["fa"]), n0r),
            ("DECK|g>0", s1.index[0], float(s1.iloc[0]["f1"]), float(s1.iloc[0]["fa"]), n1r)]
    return cfg, rows


def summary(df: pd.DataFrame, by=("det",)):
    g = df.groupby(list(by))
    out = g.agg(f1=("f1", "mean"), f1_sd=("f1", "std"), precision=("precision", "mean"),
                recall=("recall", "mean"), delay=("median_delay", "median"),
                fa=("fa_per_1000", "mean"), runtime=("runtime", "mean"), runs=("f1", "size"))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        tune()
    else:
        bench, mode = cmd, sys.argv[2] if len(sys.argv) > 2 else "tuned"
        df = load(bench, mode)
        if "f1" in df:
            print(summary(df).sort_values("f1", ascending=False).round(3).to_string())
            piv, ar, fr, tests = rank_table(df.dropna(subset=["f1"]))
            print("\nAverage F1 rank:\n", ar.round(2).to_string())
            if fr is not None:
                print(f"Friedman chi2={fr.statistic:.1f} p={fr.pvalue:.2e} over {len(piv)} conditions")
            for c, t in sorted(tests.items(), key=lambda kv: kv[1]["p_holm"]):
                print(f"  DECK vs {c:11s} W/T/L={t['wins']}/{t['ties']}/{t['losses']}  p_holm={t['p_holm']:.2e}")
        else:
            print(df.groupby(["det", "psi"]).fa_per_1000.mean().unstack().round(3).to_string())
