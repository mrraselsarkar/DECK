import pickle,numpy as np
res=pickle.load(open('../results/devloop/r7a_traces.pkl','rb'))
tol=2000
for key,r in res.items():
    tr=r['tr']; t=np.array(tr['t']); p=np.array(tr['p']); s=np.array(tr['s']); d=np.array(r['drifts']); al=set(int(a) for a in r['alarms'])
    a=r['alpha']
    # s is nan when? adaptive: computed always (rel=0 ->?)
    print(key,'T',r['T'],'tests',len(t),'alarms',len(al),'alpha',round(a,4))
    # per alarm: s at alarm test, and previous test, tp?
    used=set(); line=[]
    for x in sorted(al):
        i=np.where(t==x)[0][0]
        tp=any(dd<=x<=dd+tol for dd in d)
        line.append(('*' if tp else '.')+'%.4f/%.4f'%(s[i-1] if i>0 else -1,s[i]))
    print('  ',' '.join(line))
    print('   s quantiles all tests',np.nanquantile(s,[.5,.85,.95]).round(4))
