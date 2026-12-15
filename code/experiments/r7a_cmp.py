"""Per-kind scores and paired wins/ties/losses of a tag vs DECK and Raw-MMD on devreal (records only)."""
import sys,json,os
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
from experiments import devloop as L
tag=sys.argv[1]; bench=sys.argv[2] if len(sys.argv)>2 else 'devreal'
c=pd.DataFrame(L._rows(os.path.join(L.OUT,tag+'.jsonl'),lambda r:r.get('bench')==bench))
ref=L.reference([bench])
key=['stream','kind','psi','seed']
for d in (c,ref): d['psi']=d['psi'].astype(str)
print(tag,'n=',len(c))
print('F1 %.3f  prec? fa/1k %.3f'%(c.f1.mean(),c.fa_per_1000.mean()))
cols=[k for k in ('precision','recall','n_alarms') if k in c.columns]
print(c[cols].mean().round(3).to_dict() if cols else list(c.columns))
for name,df in (('cand',c),('DECK',ref[ref.det=='DECK']),('Raw-MMD',ref[ref.det=='Raw-MMD'])):
    print('%-8s'%name, df.groupby('kind').f1.mean().round(3).to_dict(), 'all %.3f'%df.f1.mean())
cc=c.set_index(key).f1
for d in ('DECK','Raw-MMD'):
    rr=ref[ref.det==d].set_index(key).f1; j=cc.index.intersection(rr.index); dd=cc.loc[j]-rr.loc[j]
    print('vs',d,'W/T/L',int((dd>1e-9).sum()),int((dd.abs()<=1e-9).sum()),int((dd<-1e-9).sum()))
