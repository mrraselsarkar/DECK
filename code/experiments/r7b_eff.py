"""Adjacent-window effect sizes along each devreal stream (observed unbiased Gaussian MMD^2, max over
the bandwidths of DECK, no permutation) and their rank at the documented drifts.  GPU kernels."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from deck import gpu
from deck.core import BlockPermMMDTest
from deck.base import median_sq_dist

def mmd(P, C, mults=(0.25, 0.5, 1.0, 2.0, 4.0)):
    Z = torch.cat([P, C]); D = gpu.sq_dists_t(Z)
    med = gpu.median_offdiag_t(D)
    n, m = P.shape[0], C.shape[0]
    out = []
    for c in mults:
        K = torch.exp(-D / (c * med)); K.fill_diagonal_(0)
        kpp, kcc, kpc = K[:n, :n].sum(), K[n:, n:].sum(), K[:n, n:].sum()
        out.append(float(kpp / (n * (n - 1)) + kcc / (m * (m - 1)) - 2 * kpc / (n * m)))
    return max(out)

if __name__ == "__main__":
    nP, m = int(sys.argv[1]), int(sys.argv[2])
    kinds = sys.argv[3].split(",")
    for bench_spec in B.stream_specs("devreal"):
        if bench_spec["kind"] not in kinds or bench_spec["stream"] != os.environ.get("R7B_STREAM","inc_bal"):
            continue
        X, y, dr = B.load_stream("devreal", bench_spec)
        mu, sd = X[:1200].mean(0), X[:1200].std(0); sd[sd < 1e-8] = 1
        Z = gpu.to_dev((X - mu) / sd)
        cs = list(range(1200, len(X) - m, m)); cs = [c for c in cs if c - nP >= 1200]
        s = np.array([mmd(Z[c - nP:c], Z[c:c + m]) for c in cs])
        cs = np.array(cs)
        print(bench_spec["kind"], bench_spec["seed"], "drifts", list(dr), "n", len(s), "q85 %.4f max %.4f" % (np.quantile(s, .85), s.max()))
        for d in dr:
            ix = [i for i, c in enumerate(cs) if c <= d + 2 * m and c + m > d - 0]  # windows whose C overlaps or follows the drift
            ix = [i for i, c in enumerate(cs) if d - m < c <= d + 2000]
            print("   drift", d, "ratio to q85 / pct rank of max window:", [(int(cs[i]), round(s[i] / np.quantile(s, .85), 2), round((s < s[i]).mean(), 2)) for i in ix])
        top = np.argsort(-s)[:6]
        print("   top windows", [(int(cs[i]), round(s[i] / np.quantile(s, .85), 2)) for i in top])
