"""Paired comparison of two devloop tags on one bench: python experiments/r7b_cmp.py BENCH TAG_ON TAG_OFF  (CPU, reads records)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from r7b_board import load, OUT
bench, a, b = sys.argv[1:4]
on, off = load(os.path.join(OUT, a + ".jsonl"), None, bench), load(os.path.join(OUT, b + ".jsonl"), None, bench)
ks = sorted(set(k[1] for k in on))
print(bench, "n", len(on), len(off))
for nm, r in ((b, off), (a, on)):
    print("  %-10s F1 %.3f alarms %4d prec %.3f rec %.3f FA/1k %.3f" % (nm, np.mean([v[0]["f1"] for v in r.values()]), sum(v[1] for v in r.values()),
          np.mean([v[0]["precision"] for v in r.values()]), np.mean([v[0]["recall"] for v in r.values()]), np.mean([v[0]["fa_per_1000"] for v in r.values()])),
          {k: round(float(np.mean([v[0]["f1"] for q, v in r.items() if q[1] == k])), 3) for k in ks})
d = np.array([on[q][0]["f1"] - off[q][0]["f1"] for q in on if q in off])
print("   paired W/T/L", (d > 1e-9).sum(), (abs(d) <= 1e-9).sum(), (d < -1e-9).sum(), "mean %+.3f" % d.mean())
