import json, sys, numpy as np, collections
reg = json.load(open("../results/devloop/regimes3.json"))
rows = [json.loads(l) for l in open("../results/devloop/r7_base.jsonl")]
def lab_alarms(al, dr, tol):
    used=set(); out=[]
    for a in al:
        l=0
        for d in sorted(dr):
            if d not in used and d<=a<=d+tol: used.add(d); l=1; break
        out.append(l)
    return out
S=[]
for r in rows:
    if "error" in r: continue
    b=r["bench"]; key=f"{b}|{r['stream']}|{r['kind']}|{r['psi']}|{r['seed']}"
    rg = 0 if b=="devreal" else reg.get(key)
    if rg!=0: continue
    al=r["alarms"]; lab=lab_alarms(al, r["drifts"], r["tol"]) if r["drifts"] else [0]*len(al)
    prev=1200; Ls=[]
    for a in al: Ls.append(a-prev); prev=a+1
    S.append((b, r["kind"], Ls, lab))
for Ls_thr in (2400, 2800, 3200):
  for K in (2,3,4,5):
    out=collections.defaultdict(lambda:[0,0,0])  # bench group -> [n alarms act TP, act FP, total TP,..]
    agg=collections.defaultdict(lambda: np.zeros(4,int))
    for b,kind,Ls,lab in S:
        grp = b if b!="devreal" else ("devreal-ramp" if kind in("incabr","increc","gradual") else "devreal-abrupt")
        for k in range(len(Ls)):
            act = k>=K and all(x<=Ls_thr for x in Ls[k-K:k])
            agg[grp][2*lab[k]+0]+=0
            agg[grp][(lab[k])*2 + int(act)] += 1   # [FP inactive, FP active, TP inactive, TP active]
    print(f"Ls<={Ls_thr} K={K}: " + " | ".join(f"{g}: FPact {v[1]}/{v[0]+v[1]} TPact {v[3]}/{v[2]+v[3]}" for g,v in sorted(agg.items())))
