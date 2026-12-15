import sys, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from deck.core import DECK, make_raw_mmd
from deck.synthetic import ar1_stream, apply_drift

CFGS = {
  "raw":            dict(kind="raw"),
  "pw":             dict(block="pw"),
  "c1.0":           dict(c_gap=1.0),
  "c1.5":           dict(c_gap=1.5),
  "c2.0":           dict(c_gap=2.0),
  "c1.5_u2":        dict(c_gap=1.5, r_used=2.0),
  "c1.5_geomU":     dict(c_gap=1.5, geom_on_used=True),
  "c1.5_burn600":   dict(c_gap=1.5, burnin=600),
  "c2.0_burn600":   dict(c_gap=2.0, burnin=600),
}
def make(name):
    c = dict(CFGS[name])
    if c.pop("kind", None) == "raw":
        return make_raw_mmd(arl0=5000)
    c.setdefault("burnin", 300)
    return DECK(arl0=5000, run_rule=1, pooled=False, **c)  # DECK v1 settings (n0 = 300)

def job(a):
    name, phi, seed, mode = a
    rng = np.random.default_rng(seed)
    if mode == "null":
        X = ar1_stream(20000, 20, phi, np.random.default_rng(500 + seed))
        det = make(name); al = det.run(X, seed=seed)
        burn = det.burnin
        return (name, phi, mode, len(al) * 1000.0 / (20000 - burn), det.b_, getattr(det, "gap_", 0), det.m_)
    X = ar1_stream(10000, 20, phi, np.random.default_rng(900 + seed))
    X = apply_drift(X, 5000, "mean_sub", 1.5, np.random.default_rng(seed), rank=3)
    det = make(name); al = det.run(X, seed=seed)
    post = al[al >= 5000]; pre = al[al < 5000]
    delay = (post[0] - 5000) if len(post) and post[0] - 5000 <= 2000 else np.nan
    return (name, phi, mode, delay, len(pre), det.b_, det.m_)

if __name__ == "__main__":
    jobs = [(n, phi, s, mode) for n in CFGS for phi in [0.0, 0.5, 0.8, 0.9, 0.95]
            for s in range(8) for mode in ["null", "drift"]]
    with Pool(19) as pool:
        res = pool.map(job, jobs, chunksize=2)
    import collections
    tab = collections.defaultdict(dict)
    for r in res:
        tab[(r[0], r[1])].setdefault(r[2], []).append(r[3:])
    print(f"{'cfg':14s} {'phi':>5s} | FA/1000(target 0.2)  b  gap  m | det-rate  delay  preFA")
    for (n, phi), d in sorted(tab.items(), key=lambda kv: (list(CFGS).index(kv[0][0]), kv[0][1])):
        nl = np.array([x[0] for x in d["null"]]); bb = d["null"][0][1]; gg = d["null"][0][2]; mm = d["null"][0][3]
        dl = np.array([x[0] for x in d["drift"]], dtype=float); pre = np.mean([x[1] for x in d["drift"]])
        print(f"{n:14s} {phi:5.2f} | {nl.mean():6.3f}               {bb:3d} {gg:3d} {mm:4d} | {np.mean(~np.isnan(dl)):.2f}  {np.nanmean(dl) if np.any(~np.isnan(dl)) else float('nan'):6.0f}  {pre:.2f}")
