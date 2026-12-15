import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bench as B
from deck.var_movref import MovRefDECK
from deck.core import dependence_profile, choose_blocks
out = []
for bench in sys.argv[1].split(","):
    for spec in B.stream_specs(bench):
        X, y, dr = B.load_stream(bench, spec)
        d = MovRefDECK(gate="either", gate_alpha=0.05, n0=800, m0=400, ref_cur_ratio=1, arl0=1e5,
                       dep={"arl0": 2000.0, "n0": 1000, "m0": 400, "ref_cur_ratio": 1, "grow": 0})
        nb = d.burnin; B0 = X[:nb]; mu = B0.mean(0); sd = B0.std(0); sd[sd < 1e-8] = 1
        Z = (B0 - mu) / sd
        prof = dependence_profile(Z, pooled=True)
        b, gap = choose_blocks(prof)
        d._gate(Z, b, gap, prof, np.random.default_rng(int(spec["seed"]) + 777))
        print(bench, spec["stream"], spec["kind"], spec["psi"], spec["seed"], "b", b, "g", gap,
              "p", d.gate_p_, "unres", d.unres_, flush=True)
