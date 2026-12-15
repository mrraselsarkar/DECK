"""CPU/GPU equivalence of the DECK kernel path.

Runs DECK, DECK with b = 1 and Raw-MMD on held-out streams once with the NumPy
path (DECK_DEVICE=cpu, in a subprocess) and once on the GPU, and compares the
alarms and the p-value traces.  Usage: python tests/test_gpu_equivalence.py
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

CASES = [
    ("DECK", dict(arl0=20000.0, n0=1200, m0=240), dict(stream="UWave", kind="mean", psi=0.0, seed=100)),
    ("DECK", dict(arl0=20000.0, n0=1200, m0=240), dict(stream="Yoga", kind="prior", psi=0.9, seed=101)),
    ("DECK", dict(arl0=5000.0, n0=600, m0=120), dict(stream="UWave", kind="cov", psi=0.9, seed=100)),
    ("DECK-iid", dict(arl0=20000.0, n0=1200, m0=240), dict(stream="Yoga", kind="gradual", psi=0.0, seed=100)),
    ("Raw-MMD", dict(arl0=100000.0, n0=1200, m0=240), dict(stream="UWave", kind="prior", psi=0.0, seed=101)),
]


def run_cases():
    from experiments.bench import build, load_stream
    out = []
    for det, p, spec in CASES:
        X, _, _ = load_stream("heldout", spec)
        d = build(det, p)
        t0 = time.perf_counter()
        al = d.run(X, None, seed=int(spec["seed"]))
        out.append(dict(det=det, alarms=[int(a) for a in al], p=[float(v) for v in d.trace_["p"]],
                        sec=time.perf_counter() - t0))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        print(json.dumps(run_cases()))
        sys.exit(0)
    env = dict(os.environ, DECK_DEVICE="cpu")
    cpu = json.loads(subprocess.run([sys.executable, __file__, "--child"], env=env, capture_output=True,
                                    text=True, check=True).stdout.strip().splitlines()[-1])
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (gpu-compute rule)")
    gpu = run_cases()
    ok = True
    for (det, p, spec), a, b in zip(CASES, cpu, gpu):
        same = a["alarms"] == b["alarms"]
        dp = np.max(np.abs(np.array(a["p"]) - np.array(b["p"]))) if len(a["p"]) == len(b["p"]) else np.inf
        ok &= same
        print(f"{det:8s} {spec['stream']:5s} {spec['kind']:7s} psi={spec['psi']}: alarms equal={same} "
              f"max|dp|={dp:.2e} cpu {a['sec']:.1f}s gpu {b['sec']:.1f}s")
    print("ALL EQUAL" if ok else "DIFFERENCES FOUND")
