"""Trace of the fixed-reference p-values and the adjacent-test p-values of DECKR7b on one devreal stream.
Usage: python experiments/r7b_diag.py STREAM KIND SEED [restart]     GPU (CUDA) run, CPU for printing."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from deck.var_r7b import DECKR7b
cfg = json.load(open(os.path.join(os.path.dirname(HERE), "..", "results", "devloop", "r7_base_cfg.json")))[0]
stream, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg["restart"] = sys.argv[4] if len(sys.argv) > 4 else "stale"
cfg["beta"] = 1.0   # every rejection is flagged: alarms equal DECK's; we only read the traces
spec = dict(stream=stream, kind=kind, psi=None, seed=seed)
X, y, drifts = B.load_stream("devreal", spec)
d = DECKR7b(**cfg)
al = d.run(X, seed=seed)
print("drifts", list(drifts), "alarms", al.tolist())
tr = d.trace_
for t, p, pa in zip(tr["t"], tr["p"], tr["padj"]):
    print(t, f"{p:.2e}", "" if np.isnan(pa) else f"adj {pa:.2e}")
