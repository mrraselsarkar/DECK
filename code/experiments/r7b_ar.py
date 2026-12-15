"""ardev: null false alarms per 1,000 samples and F1 on drifts of two tags.  python experiments/r7b_ar.py TAG [TAG...]  (CPU)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "results", "devloop"))
for tag in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(OUT, tag + ".jsonl"))]
    rows = [r for r in rows if r["bench"] == "ardev" and "error" not in r]
    nul = [r for r in rows if r["kind"] == "null"]
    fa = 1000 * sum(len(r["alarms"]) for r in nul) / sum(r["T"] for r in nul)
    by = {}
    for r in nul:
        by.setdefault(str(r["psi"]), []).append(1000 * len(r["alarms"]) / r["T"])
    dr = [evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])["f1"] for r in rows if r["kind"] != "null"]
    print(f"{tag}: n={len(rows)} null FA/1k pooled {fa:.3f} mean-of-streams {np.mean([1000*len(r['alarms'])/r['T'] for r in nul]):.3f} F1 drifts {np.mean(dr):.3f}",
          {k: round(float(np.mean(v)), 3) for k, v in sorted(by.items())})
