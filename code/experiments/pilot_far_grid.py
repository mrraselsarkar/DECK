"""Pilot: per-test FAR of the block-permutation test vs block length / gap.
Fixed reference, consecutive disjoint current windows, no reset."""
import sys, math, itertools, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from deck.core import BlockPermMMDTest, auto_block_length
from deck.base import sq_dists
from deck.synthetic import ar1_stream

def one(cfg):
    phi, b, g, seed = cfg
    rng = np.random.default_rng(seed)
    kC, kR = 3, 15
    n, m = kR*b, kC*b
    ntest = 20
    X = ar1_stream(n + ntest*m, 20, phi, np.random.default_rng(1000+seed))
    keep = np.arange(b) < (b-g)
    R = X[:n][np.tile(keep, kR)]
    test = BlockPermMMDTest(b=b, gap=g, p_max=999)
    ps = []
    for j in range(ntest):
        C = X[n+j*m:n+(j+1)*m][np.tile(keep, kC)]
        Z = np.vstack([R, C]); Z = (Z - X[:n].mean(0))/X[:n].std(0)
        ps.append(test.pvalue(sq_dists(Z), kR, kC, rng)["p"])
    return (phi, b, g, ps)

if __name__ == "__main__":
    cfgs = []
    for phi in [0.5, 0.8, 0.9]:
        for b in [10, 20, 40, 60, 100]:
            for g in sorted(set([0, b//4, b//2])):
                for s in range(25):
                    cfgs.append((phi, b, g, s))
    with Pool(18) as pool:
        res = pool.map(one, cfgs, chunksize=4)
    agg = {}
    for phi, b, g, ps in res:
        agg.setdefault((phi, b, g), []).extend(ps)
    for (phi, b, g), ps in sorted(agg.items()):
        ps = np.array(ps)
        print(f"phi={phi} b={b:3d} gap={g:2d}  FAR@.05={np.mean(ps<=.05):.3f}  FAR@.01={np.mean(ps<=.01):.3f}")
