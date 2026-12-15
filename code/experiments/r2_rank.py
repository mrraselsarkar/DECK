"""Rank the DECK3 configurations of each burn-in regime on its development realizations
(selection rule: highest mean F1 over the regime's realizations, ties by fewer false alarms)."""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import devloop as L  # noqa: E402

KEYS = {0: None, 1: "dep", 2: "ld"}


def short(p, reg):
    p = json.loads(p)
    d = p if reg == 0 else p.get(KEYS[reg], {})
    return f"A={d.get('arl0'):g} ({d.get('n0')},{d.get('m0')}) stats={d.get('stats') or '-'} lag={d.get('lag')}"


def rank(tag, reg, top=12):
    df = pd.DataFrame(L._rows(os.path.join(L.OUT, f"{tag}.jsonl")))
    n = df.groupby("params").size().max()
    g = df.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
    g = g[g.n == n].sort_values(["f1", "fa"], ascending=[False, True])
    per = df.pivot_table(index="params", columns="bench", values="f1", aggfunc="mean")
    print(f"\n== regime {reg} ({tag}): {n} realizations")
    for p, v in g.head(top).iterrows():
        sets = " ".join(f"{b} {per.loc[p, b]:.3f}" for b in per.columns if pd.notna(per.loc[p, b]))
        print(f"  F1 {v.f1:.3f} FA {v.fa:.3f} | {sets} | {short(p, reg)}")
    return g


if __name__ == "__main__":
    for reg in (0, 1, 2):
        rank(f"r2_R{reg}", reg)
