import pickle, sys, numpy as np
res = pickle.load(open(sys.argv[1], "rb"))
tol = {"devreal": 2000, "devwide": 1500}
rows = []
for r in res:
    sp = r["spec"]; tl = tol[r["bench"]]; dr = sorted(r["drifts"]); used = set()
    tr = r["trace"]; t = r["nb"]; n = r["n"]; m = r["m"]
    sb, ss = r["eff"][(800, 400)]
    for k, a in enumerate(r["alarms"]):
        lab = 0
        for d in dr:
            if d not in used and d <= a <= d + tl:
                used.add(d); lab = 1; break
        sel = (tr["t"] > t + n) & (tr["t"] < a - m)   # prelude tests before the 2 rejecting
        pre = tr["p"][sel]; stp = tr["stat"][sel]
        # adjacent effect around alarm (boundaries in the last 2 windows) vs earlier quantile
        hist = ss[sb < a - 2 * m]
        near = ss[(sb > a - 2 * m - 400) & (sb <= a - m)]
        q85 = np.quantile(hist, .85) if len(hist) >= 8 else np.nan
        ratio = near.max() / q85 if len(near) and q85 > 0 else np.nan
        rows.append((r["bench"], sp["kind"], sp["stream"], sp.get("psi"), k, a - t, lab, len(pre), np.mean(np.log10(pre + 1e-4)) if len(pre) else np.nan, ratio, np.median(ss[sb < a - 400]) if (sb < a-400).sum() else np.nan))
        t = a + 1
import pandas as pd
df = pd.DataFrame(rows, columns="bench kind stream psi k L lab npre lp ratio medeff".split())
pd.set_option("display.width", 200)
df.to_pickle(sys.argv[1] + ".df")
print(df.groupby(["bench", "lab"]).agg(n=("L", "size"), Lmed=("L", "median"), L25=("L", lambda x: x.quantile(.25)), npre=("npre", "mean"), lp=("lp", "mean"), ratio=("ratio", "median")))
print(df.groupby(["bench", "kind", "lab"]).agg(n=("L", "size"), Lmed=("L", "median"), npre=("npre", "mean"), lp=("lp", "mean"), ratio=("ratio", "median")))
