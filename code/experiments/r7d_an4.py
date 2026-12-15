import pickle, numpy as np, collections
res = pickle.load(open("../results/r7d/rec_devreal.pkl","rb"))
S=[]
for r in res:
    al=r["alarms"]; used=set(); lab=[]
    for a in al:
        l=0
        for d in sorted(r["drifts"]):
            if d not in used and d<=a<=d+2000: used.add(d); l=1; break
        lab.append(l)
    prev=1200; Ls=[]
    for a in al: Ls.append(a-prev); prev=a+1
    S.append((r["spec"]["kind"], Ls, lab))
for kind in ("abrupt","incabr","increc","gradual"):
    print(kind, [len(x[1]) for x in S if x[0]==kind])
for thr in (2400,2800,3200):
  for K in (2,3,4):
    agg=collections.defaultdict(lambda: np.zeros(4,int))
    for kind,Ls,lab in S:
        for k in range(len(Ls)):
            act = k>=K and all(x<=thr for x in Ls[k-K:k]); agg[kind][lab[k]*2+int(act)]+=1
    print(thr,K," | ".join(f"{g}: FPact {v[1]}/{v[0]+v[1]} TPact {v[3]}/{v[2]+v[3]}" for g,v in sorted(agg.items())))
