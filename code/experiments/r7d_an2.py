import json, sys, numpy as np, collections
reg = json.load(open("../results/devloop/regimes3.json"))
rows = [json.loads(l) for l in open("../results/devloop/r7_base.jsonl")]
print(collections.Counter(r["bench"] for r in rows))
def lab_alarms(al, dr, tol):
    used=set(); out=[]
    for a in al:
        l=0
        for d in sorted(dr):
            if d not in used and d<=a<=d+tol: used.add(d); l=1; break
        out.append(l)
    return out
data = collections.defaultdict(list)
for r in rows:
    if "error" in r: continue
    b=r["bench"]; key=f"{b}|{r['stream']}|{r['kind']}|{r['psi']}|{r['seed']}"
    rg = reg.get(key)
    if r.get("branch") is not None and b!="devreal": rg = int(float(r["branch"])) if rg is None else rg
    if b=="devreal": rg=0
    al=r["alarms"]; lab=lab_alarms(al, r["drifts"], r["tol"]) if r["drifts"] else [0]*len(al)
    prev=1200
    for k,(a,l) in enumerate(zip(al,lab)):
        data[b].append((rg, r["kind"], k, a-prev, l)); prev=a+1
for b,v in data.items():
    print(b)
    for rg in sorted(set(x[0] for x in v if x[0] is not None)):
        w=[x for x in v if x[0]==rg]
        for l in (1,0):
            L=np.array([x[3] for x in w if x[4]==l])
            if len(L): print(f"  regime {rg} lab {l}: n={len(L)} frac L<=2000 {np.mean(L<=2000):.2f} L<=2500 {np.mean(L<=2500):.2f} L<=3000 {np.mean(L<=3000):.2f} med {np.median(L):.0f}")
