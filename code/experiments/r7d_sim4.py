import sys; sys.path.insert(0,"experiments")
from r7d_sim import *
import pandas as pd
def ev2(st, vq=0.85, k0=8, m=400, vn=800):
    b, s = st["b"], st["s"]; s0 = st["s0"].std(ddof=1)
    rows=[]; t=1200; used=set()
    for a in st["alarms"]:
        c2=a-m+1; lo=t+vn-1
        hist=s[b<=c2-2*m]  # boundaries before the windows
        hist=s[b<=a]  # fallback (approx. screen history up to flag time)
        sp=[]
        for cj in (c2-m, c2):
            sel=(b>max(cj-m,lo))&(b<=cj); sp.append(s[sel].max() if sel.any() else -9)
        # ratio per span relative to q85 of history before that boundary (use boundary-wise flag)
        lab=0
        for d in sorted(st["drifts"]):
            if d not in used and d<=a<=d+st["tol"]: used.add(d); lab=1; break
        q85=np.quantile(s[b<c2-2*m],vq) if (b<c2-2*m).sum()>=k0 else np.nan
        rows.append(dict(L=a-t,lab=lab,ratio=min(sp)/q85 if q85>0 else np.nan, z=min(sp)/s0, q85z=q85/s0))
        t=a+1
    return rows
if __name__=="__main__":
    R=[]
    for b in ("devreal","heldout","dev2","devnat","devwide","dev3","devnatwide"):
        import pickle
        f=f"../results/r7d/lvl_{b}.pkl"
        if not os.path.exists(f): continue
        for st in load(b):
            pass
    # need s0: reload with s0
    for b in ("devreal","heldout","dev2","devnat","devwide","dev3","devnatwide"):
        f=f"../results/r7d/lvl_{b}.pkl"
        if not os.path.exists(f): continue
        for r in pickle.load(open(f,"rb")):
            if "s0" not in r: continue
            sp=r["spec"]; k=(b,sp["stream"],sp["kind"],str(sp["psi"]),int(sp["seed"])); rec=rd.get(k) or reg_recs.get(k)
            if rec is None: continue
            st=dict(b=r["b"],s=r["s"],s0=r["s0"],alarms=rec["alarms"],drifts=rec["drifts"],tol=rec["tol"])
            for row in ev2(st): row.update(bench=b,kind=sp["kind"]); R.append(row)
    df=pd.DataFrame(R); df.to_pickle("../results/r7d/events3.df")
    print(df.groupby(["bench","lab"]).agg(n=("L","size"),ratio=("ratio","median"),z=("z","median")).round(2))
    ramp=lambda x:(x.bench=="devreal")&x.kind.isin(["incabr","increc"])&(x.lab==0)
    other=lambda x:(x.bench!="devreal")&(x.lab==1)
    for vk in (1.5,3.0):
      for Ls in (2000,2400):
        for za in (None,6,10,15,25):
            m=(df.L<=Ls)&(df.ratio<vk)
            if za: m&=df.z<za
            print(f"vk={vk} Ls={Ls} za={za}: ramp FP rem {m[ramp(df)].mean():.2f} | TP rem " + ", ".join(f"{b} {int(m[other(df)&(df.bench==b)].sum())}/{int((other(df)&(df.bench==b)).sum())}" for b in ("heldout","dev2","devnat","devwide","dev3","devnatwide")))
