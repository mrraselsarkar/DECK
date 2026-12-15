"""Real drift under serial dependence: analysis of the benches "pamap" and "dalia".

The rules were fixed in results/r8_realdep_rule.md before any data was loaded.  Each bench was scored once
with every detector frozen (results/tuned.json).  The activity labels define the change points, so no
detector received them; the three label-based baselines could not run, and DECK is compared with the 11
label-free baselines of the main table.  The data-blind Clock is the reference.

Per bench: mean F1, precision, recall, false alarms per 1,000 samples, mean delay, average rank, the
Friedman test and the paired Wilcoxon tests of DECK against each baseline with zero differences split and
Holm correction (analyze.rank_table), the burn-in regime of DECK per stream, and the wording of the rule
("win", "loss" or "mixed").

CPU bookkeeping on stored alarm records (no detector runs here).
Run from code/:  python experiments/r8_realdep.py   ->  results/summary_realdep.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import analyze as A  # noqa: E402
from experiments.devloop import MAIN14  # noqa: E402

LABEL_BASED = ["ADWIN", "HDDM-A", "HDDM-W"]
BASE11 = [d for d in MAIN14 if d not in LABEL_BASED]
DETS = ["DECK"] + BASE11
BENCHES = {"pamap": "PAMAP2", "dalia": "PPG-DaLiA"}
ALPHA = 0.05


def one(bench: str) -> dict:
    df = A.load(bench, "tuned")
    df["psi"] = df["psi"].astype(float).fillna(-1.0)  # real streams carry no psi (as in make_tables.real_table)
    missing = [d for d in DETS + ["Clock"] if d not in set(df.det)]
    if missing:
        raise SystemExit(f"{bench}: records missing for {missing}")
    n_units = df[df.det == "DECK"].shape[0]
    for d in DETS + ["Clock"]:
        if df[df.det == d].shape[0] != n_units:
            raise SystemExit(f"{bench}: {d} has {df[df.det == d].shape[0]} records, DECK has {n_units}")
    main = df[df.det.isin(DETS)]
    piv, avg_rank, fr, tests = A.rank_table(main, "f1", "DECK")
    if piv.shape[0] != n_units or piv.shape[1] != len(DETS):
        raise SystemExit(f"{bench}: paired table has shape {piv.shape}, expected ({n_units}, {len(DETS)})")
    rows = {}
    for d in DETS + ["Clock"]:
        g = df[df.det == d]
        rows[d] = dict(f1=float(g.f1.mean()), precision=float(g.precision.mean()), recall=float(g.recall.mean()),
                       fa_per_1000=float(g.fa_per_1000.mean()), mean_delay=float(np.nanmean(g.mean_delay)),
                       n_alarms=int(g.n_alarms.sum()), detected=int(g.detected.sum()), n_drifts=int(g.n_drifts.sum()),
                       rank=float(avg_rank[d]) if d in avg_rank.index else None,
                       runtime_s=float(g.runtime.sum()))
    better = [c for c, t in tests.items() if t["p_holm"] < ALPHA and piv["DECK"].mean() > piv[c].mean()]
    worse = [c for c, t in tests.items() if t["p_holm"] < ALPHA and piv["DECK"].mean() < piv[c].mean()]
    # a detected difference with equal means is assigned by the sign of the paired wins
    for c, t in tests.items():
        if t["p_holm"] < ALPHA and piv["DECK"].mean() == piv[c].mean():
            (better if t["wins"] > t["losses"] else worse).append(c)
    nodiff = [c for c in tests if c not in better and c not in worse]
    best = max(DETS, key=lambda d: rows[d]["f1"])
    if worse:
        verdict = "loss"
    elif best == "DECK":
        verdict = "win"
    else:
        verdict = "mixed"
    dk = df[df.det == "DECK"]
    regime = {}
    for s, g in dk.groupby("stream"):
        r0 = g.iloc[0]
        regime[s] = dict(q_hat=None if r0.q_hat is None else float(r0.q_hat),
                         theta_hat=None if r0.theta_hat is None else float(r0.theta_hat),
                         b=None if r0.b is None else float(r0.b),
                         branch=None if r0.branch is None or (isinstance(r0.branch, float) and np.isnan(r0.branch))
                         else float(r0.branch),
                         T=int(r0["T"]), n_drifts=int(r0.n_drifts), f1=float(g.f1.mean()),
                         n_alarms=float(g.n_alarms.mean()))
    out = dict(bench=bench, name=BENCHES[bench], n_streams=int(dk.stream.nunique()), n_units=int(n_units),
               n_drifts_per_seed=int(dk[dk.seed == dk.seed.min()].n_drifts.sum()),
               samples_per_seed=int(dk[dk.seed == dk.seed.min()]["T"].sum()),
               friedman_p=float(fr.pvalue) if fr is not None else None,
               rows=rows, tests={c: dict(t) for c, t in tests.items()},
               better=sorted(better), no_difference=sorted(nodiff), worse=sorted(worse),
               best_mean_f1=best, verdict=verdict, deck_streams=regime)
    return out


def show(o: dict):
    print(f"\n=== {o['name']} ({o['bench']}): {o['n_streams']} streams, {o['n_units']} runs, "
          f"{o['n_drifts_per_seed']} documented changes, {o['samples_per_seed']:,} samples ===")
    print(f"Friedman p = {o['friedman_p']:.3g}")
    print(f"{'detector':12s} {'F1':>6s} {'prec':>6s} {'rec':>6s} {'FA/1k':>7s} {'delay':>7s} {'rank':>5s} {'alarms':>7s}"
          f"   DECK vs: W/T/L  p_holm")
    for d in sorted(o["rows"], key=lambda k: -o["rows"][k]["f1"]):
        r = o["rows"][d]
        t = o["tests"].get(d)
        extra = f"   {t['wins']}/{t['ties']}/{t['losses']}  {t['p_holm']:.3f}" if t else ""
        rk = f"{r['rank']:.2f}" if r["rank"] is not None else "  -"
        print(f"{d:12s} {r['f1']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} {r['fa_per_1000']:7.3f} "
              f"{r['mean_delay']:7.0f} {rk:>5s} {r['n_alarms']:7d}{extra}")
    print(f"DECK better than {len(o['better'])}, no difference {len(o['no_difference'])}, worse than {len(o['worse'])}"
          f"  (of {len(o['tests'])});  highest mean F1: {o['best_mean_f1']};  wording by the rule: {o['verdict'].upper()}")
    if o["worse"]:
        print("  statistically better than DECK:", ", ".join(o["worse"]))
    print("  DECK per stream (q_hat, theta_hat, b, F1, alarms, changes):")
    for s, g in o["deck_streams"].items():
        print(f"    {s:12s} q={g['q_hat']} theta={g['theta_hat'] if g['theta_hat'] is None else round(g['theta_hat'], 2)} "
              f"b={g['b']} F1={g['f1']:.3f} alarms={g['n_alarms']:.1f} changes={g['n_drifts']} T={g['T']}")


def main():
    res = {}
    for b in BENCHES:
        if not os.path.exists(os.path.join(A.RAW, f"{b}__tuned.jsonl")):
            print(f"{b}: no records yet")
            continue
        res[b] = one(b)
        show(res[b])
    if res:
        with open(os.path.join(A.RES, "summary_realdep.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("\nwritten results/summary_realdep.json")


if __name__ == "__main__":
    main()
