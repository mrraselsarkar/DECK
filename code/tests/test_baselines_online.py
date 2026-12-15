"""Sanity tests for the Scan-B and NEWMA baselines (run as a script)."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, ".")
import numpy as np
from deck.baselines_online import ScanB, NEWMA, scanb_arl, scanb_threshold

D = 20
SEEDS = (0, 1, 2, 3, 4)


def iid(T, seed):
    return np.random.default_rng(1000 + seed).standard_normal((T, D))


def ar1(T, seed, rho=0.8):
    rng = np.random.default_rng(2000 + seed)
    e = rng.standard_normal((T, D))
    x = np.empty((T, D)); x[0] = e[0]
    for t in range(1, T):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    return x


def shifted(seed, T=10000, tau=5000):
    x = iid(T, seed)
    x[tau:, :3] += 1.0
    return x


def fa_rate(det, gen, T=20000):
    n = sum(len(det.run(gen(T, s), seed=s)) for s in SEEDS)
    return 1000.0 * n / (T * len(SEEDS))


def main():
    # threshold inversion round trip
    b = scanb_threshold(5000, 50)
    assert abs(scanb_arl(b, 50) - 5000) < 1e-3 * 5000
    print("Scan-B analytic threshold b(ARL0=5000, B0=50) = %.4f" % b)
    for det in (ScanB(arl0=5000), NEWMA(arl0=5000)):
        print("\n==", det.name, det.params())
        print("target false alarms / 1000 samples: %.3f" % (1000 / 5000))
        print("iid N(0,I_20): %.3f per 1000" % fa_rate(det, iid))
        print("AR(1) rho=.8 : %.3f per 1000" % fa_rate(det, ar1))
        delays = []
        for s in SEEDS:
            al = det.run(shifted(s), seed=s)
            # A false alarm in the 300 samples before tau makes the detector's new
            # burn-in straddle the change (inherent to the reset rule): skip those.
            if np.any((al >= 4700) & (al < 5000)):
                print("  seed %d skipped (false alarm just before tau)" % s)
                continue
            post = al[al >= 5000]
            assert post.size and post[0] - 5000 < 300, (det.name, s, al)
            delays.append(int(post[0] - 5000))
        assert len(delays) >= 3
        print("mean-shift delays:", delays)
        t0 = time.perf_counter()
        det.run(iid(20000, 0), seed=0)
        print("run time per sample: %.1f us" % ((time.perf_counter() - t0) / 20000 * 1e6))
        # determinism
        x = iid(6000, 5)
        assert np.array_equal(det.run(x, seed=3), det.run(x, seed=3))
    print("\nALL OK")


if __name__ == "__main__":
    main()
