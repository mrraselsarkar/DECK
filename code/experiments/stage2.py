"""Two-stage tuning, the same for every detector.

Stage 1 runs each detector's full grid on the 32 held-out stream realizations (bench.py, mode grid).
Stage 2 runs the K configurations with the highest held-out F1 on 48 development realizations
(bench "dev2": six further USP DS streams, four drift kinds, psi in {0, 0.9}, one seed; see dev.py),
and each detector keeps the stage-2 configuration with the highest mean F1 over all 80
realizations.  DECK selects one configuration per burn-in branch (no dependence / dependence):
stage 1 keeps the top K of each branch and stage 2 selects within each branch.

Usage (from code/):
  python experiments/stage2.py select [K]   -> results/stage2_configs.json
  python experiments/bench.py run --bench dev2 --mode top --dets ...
  python experiments/stage2.py tune         -> results/tuned.json, results/tuning_report.txt
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.analyze import load, RES  # noqa: E402

K_DEFAULT = 5


def _canon(params: str, branch: int) -> str:
    """Within the dependent branch the switch and the single rule coincide (r = 1)."""
    p = json.loads(params)
    if branch == 1:
        p.pop("run_rule", None)
    return json.dumps(p, sort_keys=True)


def _rank(g: pd.DataFrame) -> pd.DataFrame:
    s = g.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
    s = s[s.n == s.n.max()]
    return s.sort_values(["f1", "fa"], ascending=[False, True])


def _branch(g: pd.DataFrame) -> pd.DataFrame:
    return g.assign(branch=(g["gap"].fillna(0) > 0).astype(int))


def select(k: int = K_DEFAULT):
    df = load("heldout", "grid")
    out = {}
    for det, g in df.groupby("det"):
        if det == "DECK":
            g = _branch(g)
            keep, per = [], {}
            for b in (0, 1):
                gb = g[g.branch == b].assign(params=lambda x: x["params"].map(lambda p: _canon(p, b)))
                gb = gb.drop_duplicates(["params", "stream", "kind", "psi", "seed"])
                per[str(b)] = [json.loads(p) for p in _rank(gb).index[:k]]
                keep += list(_rank(gb).index[:k])
            # the ablation with one configuration for all streams (DECK-one) is tuned the same way
            per["one"] = [json.loads(p) for p in _rank(g).index[:k]]
            keep += list(_rank(g).index[:k])
            out[det] = [json.loads(p) for p in dict.fromkeys(keep)]
            out["_DECK_branches"] = per
        else:
            out[det] = [json.loads(p) for p in _rank(g).index[:k]]
    json.dump(out, open(os.path.join(RES, "stage2_configs.json"), "w"), indent=1)
    print({d: len(v) for d, v in out.items()})
    return out


def _both(det_rows_h: pd.DataFrame, det_rows_d: pd.DataFrame, cfgs) -> pd.DataFrame:
    keys = {json.dumps(c, sort_keys=True) for c in cfgs}
    h = det_rows_h[det_rows_h.params.isin(keys)]
    d = det_rows_d[det_rows_d.params.isin(keys)]
    return pd.concat([h.assign(set="heldout"), d.assign(set="dev")], ignore_index=True)


def tune():
    H = load("heldout", "grid")
    D = load("dev2", "top")
    cfgs = json.load(open(os.path.join(RES, "stage2_configs.json")))
    best, report = {}, []
    for det, cl in cfgs.items():
        if det.startswith("_"):
            continue
        g = _both(H[H.det == det], D[D.det == det], cl)
        if det == "DECK":
            g = _branch(g)
            sel, rows = {}, []
            for b in (0, 1):
                gb = g[g.branch == b].assign(params=lambda x: x["params"].map(lambda p: _canon(p, b)))
                allowed = {json.dumps(c, sort_keys=True) for c in cfgs["_DECK_branches"][str(b)]}
                gb = gb[gb.params.isin(allowed)]
                gb = gb.drop_duplicates(["params", "set", "stream", "kind", "psi", "seed"])
                s = _rank(gb)
                sel[b] = (json.loads(s.index[0]), float(s.iloc[0]["f1"]), float(s.iloc[0]["fa"]), int(s.iloc[0]["n"]))
                rows.append((f"DECK|branch{b}", s.index[0], *sel[b][1:]))
            th0, th1 = sel[0][0], sel[1][0]
            dep = {"arl0": th1["arl0"], "n0": th1["n0"], "m0": th1["m0"],
                   "ref_cur_ratio": th1.get("ref_cur_ratio", 5), "grow": th1.get("grow", 0)}
            best["DECK"] = dict(th0, dep=dep)
            n = sel[0][3] + sel[1][3]
            f1 = (sel[0][1] * sel[0][3] + sel[1][1] * sel[1][3]) / n
            fa = (sel[0][2] * sel[0][3] + sel[1][2] * sel[1][3]) / n
            report.append(("DECK", json.dumps(best["DECK"], sort_keys=True), f1, fa, n))
            report += rows
            # ablation DECK-one: a single configuration for all streams, chosen the same way
            # among the stage-2 configurations that ran on every realization
            allowed = {json.dumps(c, sort_keys=True) for c in cfgs["_DECK_branches"]["one"]}
            s = _rank(g[g.params.isin(allowed)].drop(columns="branch"))
            best["DECK-one"] = json.loads(s.index[0])
            report.append(("DECK-one", s.index[0], float(s.iloc[0]["f1"]), float(s.iloc[0]["fa"]),
                           int(s.iloc[0]["n"])))
            continue
        s = _rank(g)
        best[det] = json.loads(s.index[0])
        report.append((det, s.index[0], float(s.iloc[0]["f1"]), float(s.iloc[0]["fa"]), int(s.iloc[0]["n"])))
    json.dump(best, open(os.path.join(RES, "tuned.json"), "w"), indent=1)
    with open(os.path.join(RES, "tuning_report.txt"), "w") as f:
        for r in report:
            f.write(f"{r[0]:14s} F1={r[2]:.3f} FA/1000={r[3]:.3f} runs={r[4]}  {r[1]}\n")
    print(open(os.path.join(RES, "tuning_report.txt")).read())
    return best


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(int(sys.argv[2]) if len(sys.argv) > 2 else K_DEFAULT)
    elif cmd == "tune":
        tune()
