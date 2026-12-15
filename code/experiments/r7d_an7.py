import pickle, sys, numpy as np, collections
q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
N0 = int(sys.argv[2]) if len(sys.argv) > 2 else 12
for f in sys.argv[3:]:
    res = pickle.load(open(f, "rb")); g = collections.defaultdict(list)
    for r in res:
        z = r["s"] / r["s0"].std(ddof=1)
        run = np.array([np.quantile(z[:k], q) for k in range(N0, len(z) + 1)])
        g[r["spec"]["kind"]].append((run.max(), run[-1], np.mean(run > 0.6), np.mean(run > 0.8)))
    print(f)
    for k, v in g.items():
        v = np.array(v); print(f"  {k:9s} n={len(v):2d} max-run-q: min {v[:,0].min():.2f} med {np.median(v[:,0]):.2f} max {v[:,0].max():.2f} | final med {np.median(v[:,1]):.2f} | frac>0.6 {v[:,2].mean():.2f} frac>0.8 {v[:,3].mean():.2f}")
