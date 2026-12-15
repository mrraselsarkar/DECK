"""Run DECKR7b on chosen devreal streams, print alarms next to the drifts.  GPU.
Usage: python experiments/r7b_quick.py '{"vk":3}' inc_bal:incabr:0 ..."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from deck.var_r7b import DECKR7b
from deck.metrics import evaluate
cfg = json.load(open(os.path.join(HERE, "..", "..", "results", "devloop", "r7_base_cfg.json")))[0]
cfg.update(json.loads(sys.argv[1]))
for a in sys.argv[2:]:
    st, kd, sd_ = a.split(":")
    X, y, dr = B.load_stream("devreal", dict(stream=st, kind=kd, psi=None, seed=int(sd_)))
    d = DECKR7b(**cfg); al = d.run(X, seed=int(sd_))
    e = evaluate(al, dr, len(X), 2000)
    print(a, "drifts", list(dr), "alarms", al.tolist(), "f1 %.3f" % e["f1"], "nflag", len(getattr(d, "flags_", [])))
