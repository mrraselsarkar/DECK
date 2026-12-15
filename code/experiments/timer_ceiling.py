"""Best F1 that a data-blind timer can reach under a given law of the gaps between drifts
(simulation, no data). A timer alarms every P samples; its phase is random. The score follows
deck.metrics.evaluate with tolerance tol. The best P is searched on a grid.
Also: a 'restart timer' that waits P after each alarm, which is what a windowed detector with a
loose level does. CPU bookkeeping on small arrays (alarm and drift indices).

Usage (from code/): python experiments/timer_ceiling.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deck.metrics import evaluate  # noqa: E402

rng = np.random.default_rng(7)
T, TOL = 60000, 1500


def drifts(law):
    t = int(rng.integers(3000, 4001))
    out = []
    while t <= T - 1500:
        out.append(t)
        if law[0] == "unif":
            t += int(rng.integers(law[1], law[2] + 1))
        elif law[0] == "logunif":
            t += int(np.exp(rng.uniform(np.log(law[1]), np.log(law[2]))))
        elif law[0] == "shiftexp":
            t += int(law[1] + rng.exponential(law[2]))
    return np.asarray(out)


LAWS = {"uniform 2,000-4,000 (semi-synthetic benchmark)": ("unif", 2000, 4000),
        "uniform 2,000-8,000": ("unif", 2000, 8000),
        "uniform 2,000-12,000": ("unif", 2000, 12000),
        "log-uniform 2,000-16,000": ("logunif", 2000, 16000),
        "2,000 + exponential(mean 4,000)": ("shiftexp", 2000, 4000),
        "2,000 + exponential(mean 6,000)": ("shiftexp", 2000, 6000)}
PS = [500, 750, 1000, 1500, 2000, 2500, 2800, 3000, 3500, 4000, 5000, 6000, 8000, 10000]
print(f"{'law of the gaps':42s}{'mean gap':>9s}{'drifts':>7s}{'best timer F1':>14s}{'at P':>7s}{'F1 at P=2,800':>15s}")
for name, law in LAWS.items():
    D = [drifts(law) for _ in range(300)]
    best, f2800 = (0, None), None
    for P in PS:
        f = np.mean([evaluate(np.arange(int(rng.integers(0, P)) + 1200, T, P), d, T, TOL)["f1"] for d in D])
        if f > best[0]:
            best = (f, P)
        if P == 2800:
            f2800 = f
    gaps = np.concatenate([np.diff(d) for d in D if d.size > 1])
    print(f"{name:42s}{gaps.mean():9.0f}{np.mean([d.size for d in D]):7.1f}{best[0]:14.3f}{best[1]:7d}{f2800:15.3f}")
