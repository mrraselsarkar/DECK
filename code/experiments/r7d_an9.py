import pickle, numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
S0={}
for f in ("lvl_devreal","lvl_devwide"):
    p=f"../results/r7d/{f}.pkl"
    for r in pickle.load(open(p,"rb")):
        if "s0" in r: S0[(f[4:],r["spec"]["stream"],r["spec"]["kind"],str(r["spec"]["psi"]),int(r["spec"]["seed"]))]=r["s0"].std(ddof=1)
rows=[]; m=400
for f in ("rec_devreal","rec_devwide"):
    for r in pickle.load(open(f"../results/r7d/{f}.pkl","rb")):
        sp=r["spec"]; b,s=r["eff"][(800,400)]; tl=2000 if r["bench"]=="devreal" else 1500; t=r["nb"]; used=set()
        s0=S0.get((r["bench"],sp["stream"],sp["kind"],str(sp["psi"]),int(sp["seed"])),np.nan)
        for k,a in enumerate(r["alarms"]):
            lab=0
            for d in sorted(r["drifts"]):
                if d not in used and d<=a<=d+tl: used.add(d); lab=1; break
            c2=a-m+1; lo=t+800-1
            hist=s[b<c2-2*m]; q85=np.quantile(hist,.85) if len(hist)>=8 else np.nan
            sp1=s[(b>max(c2-2*m,lo))&(b<=c2-m)]; sp2=s[(b>max(c2-m,lo))&(b<=c2)]
            pk=min(sp1.max() if len(sp1) else -9, sp2.max() if len(sp2) else -9)
            pkmax=max(sp1.max() if len(sp1) else -9, sp2.max() if len(sp2) else -9)
            rows.append(dict(bench=r["bench"],kind=sp["kind"],lab=lab,k=k,L=a-t,ratio=pk/q85 if q85>0 else np.nan,ratiomax=pkmax/q85 if q85>0 else np.nan,z=pk/s0,zmax=pkmax/s0,q85z=q85/s0))
            t=a+1
df=pd.DataFrame(rows); df.to_pickle("../results/r7d/events2.df")
print(df.groupby(["bench","kind","lab"]).agg(n=("L","size"),ratio=("ratio","median"),ratiomax=("ratiomax","median"),z=("z","median"),zmax=("zmax","median"),q85z=("q85z","median")).round(2))
neg=df[(df.bench=="devreal")&(df.lab==0)&df.kind.isin(["incabr","increc"])]
for name,pos in (("devwide weak TP",df[(df.bench=="devwide")&(df.lab==1)&df.kind.isin(["prior","gradual","cov"])]),("devwide TP",df[(df.bench=="devwide")&(df.lab==1)])):
    d=pd.concat([pos.assign(y=1),neg.assign(y=0)]).dropna(subset=["ratio","z"])
    print(name, len(pos), len(neg), {c: round(roc_auc_score(d.y,d[c]),3) for c in ["ratio","ratiomax","z","zmax","q85z","L"]})
