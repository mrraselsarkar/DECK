import pickle, sys, numpy as np, collections
for f in sys.argv[1:]:
    res=pickle.load(open(f,"rb")); g=collections.defaultdict(list)
    for r in res:
        if "s0" not in r: continue
        z=r["s"]/r["s0"].std(ddof=1)
        g[r["spec"]["kind"]].append([np.quantile(z[:k],q) for k in (len(z),) for q in (.5,.7,.85,.95)] + [np.quantile(z[:60],.85)])
    print(f)
    for k,v in g.items():
        v=np.array(v); print(f"  {k:9s} n={len(v):2d} final q50 {np.median(v[:,0]):6.2f} q70 {np.median(v[:,1]):6.2f} q85 {np.median(v[:,2]):6.2f} (min {v[:,2].min():.1f} max {v[:,2].max():.1f}) q95 {np.median(v[:,3]):6.2f} | q85@first60 {np.median(v[:,4]):.1f}")
