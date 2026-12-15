import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
rows=[]
for f in ("rec_devreal","rec_devwide"):
    for r in pickle.load(open(f"../results/r7d/{f}.pkl","rb")):
        sp=r["spec"]; tl=2000 if r["bench"]=="devreal" else 1500; tr=r["trace"]; t=r["nb"]; n=r["n"]; m=r["m"]; used=set()
        for k,a in enumerate(r["alarms"]):
            lab=0
            for d in sorted(r["drifts"]):
                if d not in used and d<=a<=d+tl: used.add(d); lab=1; break
            sel=(tr["t"]>t)&(tr["t"]<=a); P=tr["p"][sel]; S=tr["stat"][sel]
            lp=-np.log10(P+1e-6); pre=lp[:-2]
            rows.append(dict(bench=r["bench"],kind=sp["kind"],lab=lab,L=a-t,ntests=len(P),
              first=lp[0], mx_pre=pre.max() if len(pre) else 0, last_pre=pre[-1] if len(pre) else 0,
              mean_pre=pre.mean() if len(pre) else 0, n_gt1=(pre>1).sum() if len(pre) else 0,
              last2=lp[-2:].mean(), minstat=S[-2:].min(), s_first=S[0], mean_all=lp.mean()))
            t=a+1
df=pd.DataFrame(rows); df.to_pickle("../results/r7d/events.df")
neg=df[(df.bench=="devreal")&(df.lab==0)&df.kind.isin(["incabr","increc"])]
for name,pos in (("devwide TP",df[(df.bench=="devwide")&(df.lab==1)]),("devwide weak TP",df[(df.bench=="devwide")&(df.lab==1)&df.kind.isin(["prior","gradual","cov"])]),("devreal abrupt TP",df[(df.bench=="devreal")&(df.lab==1)&(df.kind=="abrupt")])):
    print(name, len(pos), "vs ramp FP", len(neg))
    d=pd.concat([pos.assign(y=1),neg.assign(y=0)])
    for c in ["L","ntests","first","mx_pre","last_pre","mean_pre","n_gt1","last2","minstat","s_first","mean_all"]:
        print(f"   {c:9s} AUC(pos higher) {roc_auc_score(d.y,d[c]):.3f}   pos med {pos[c].median():.2f}  neg med {neg[c].median():.2f}")
