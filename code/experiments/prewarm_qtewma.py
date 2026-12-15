"""Compute (and cache) the QT-EWMA threshold tables of the held-out grid on the GPU in one process,
so that grid workers do not simulate the same table concurrently.  Usage: prewarm_qtewma.py N [N ...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deck.baselines_recent import qtewma_threshold_table  # noqa: E402
from deck import gpu  # noqa: E402

if __name__ == "__main__":
    gpu.device()
    for N in [int(a) for a in sys.argv[1:]] or [2000]:
        for lam in (0.01, 0.03, 0.005, 0.1):
            t0 = time.time()
            qtewma_threshold_table(32, N, lam, (5000.0, 20000.0, 100000.0), 1_000_000, 3000)
            print("done", N, lam, round(time.time() - t0, 1), flush=True)
