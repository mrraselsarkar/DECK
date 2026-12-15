import json,numpy as np
rows=[json.loads(l) for l in open('../results/devloop/ref.jsonl')]
rows=[r for r in rows if r['bench']=='devreal' and r['det']=='DECK']
tol=2000
for r in rows:
    d=np.array(r['drifts']);a=np.array(r['alarms'])
    tp=[];kind=[]
    used=set()
    for dd in d:
        w=[x for x in a if dd<=x<=dd+tol]
        if w: used.add(w[0])
    fp=[x for x in a if x not in used]
    # fp located: within tol after any drift but not first / else
    near=[x for x in fp if any(dd<=x<=dd+tol for dd in d)]
    gaps=np.diff(a) if len(a)>1 else []
    print(r['stream'],r['kind'],r['seed'],'T',r['T'],'nd',len(d),'na',len(a),'tp',len(used),'near-dup',len(near),'branch',r['branch'],'n,m',r['n'],r['m'],'alpha %.4f'%r['alpha'],'medgap',np.median(gaps) if len(gaps) else None)
