"""Sanity / calibration checks for WB-MMD, CTM and FoMED-TKDE.

Run:  python tests/test_baselines_kernel.py [quick]
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, ".")
import numpy as np
from deck.baselines_kernel import WildBootstrapMMD, ConformalMartingale, FoMEDTKDE
from deck.synthetic import ar1_stream

ARL0 = 5000.0


def make():
    return {"WB-MMD": WildBootstrapMMD(), "CTM": ConformalMartingale(),
            "FoMED-TKDE": FoMEDTKDE()}


def far(det, X, seed):
    t0 = time.time()
    a = det.run(X, seed=seed)
    return 1000.0 * len(a) / len(X), time.time() - t0, a


def main(quick=False):
    T = 5000 if quick else 20000
    seeds = (0, 1, 2)
    print(f"False alarms per 1000 samples (T={T}); target 1000/arl0 = {1000/ARL0:.2f} "
          f"for WB-MMD and CTM (FoMED-TKDE has no ARL target; per-step alpha=0.05)")
    for label, phi in (("iid", 0.0), ("AR(0.5)", 0.5), ("AR(0.9)", 0.9)):
        for nm in make():
            r, tm = [], []
            for s in seeds:
                rng = np.random.default_rng(100 + s)
                X = ar1_stream(T, 20, phi, rng) if phi > 0 else rng.standard_normal((T, 20))
                f, dt, _ = far(make()[nm], X, s)
                r.append(f); tm.append(dt / T * 1e3)
            print(f"{label:8s} {nm:11s} FA/1000 = {np.mean(r):7.3f}  {np.round(r,3)}  ms/sample={np.mean(tm):.3f}")
    print("\nDetection delay: mean shift 1.0 sd in 3/20 coords at t=5000 (T=10000, iid)")
    for nm in make():
        d, miss, pre = [], 0, []
        for s in seeds:
            rng = np.random.default_rng(200 + s)
            X = rng.standard_normal((10000, 20)); X[5000:, :3] += 1.0
            a = make()[nm].run(X, seed=s)
            pre.append(int((a < 5000).sum()))
            post = a[a >= 5000]
            if post.size:
                d.append(int(post[0]) - 5000)
            else:
                miss += 1
        print(f"{nm:11s} delay={d} missed={miss} pre-change alarms={pre}")


if __name__ == "__main__":
    main(quick=len(sys.argv) > 1 and sys.argv[1] == "quick")
