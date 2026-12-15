import sys,os,json,numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
from experiments import devloop as L
tags=sys.argv[1:]
for b in ('devwide','devnat','ardev','devreal'):
    for t in tags:
        c=pd.DataFrame(L._rows(os.path.join(L.OUT,t+'.jsonl'),lambda r:r.get('bench')==b))
        if c.empty: continue
        if b=='ardev':
            n=c[c.kind=='null']; d=c[c.kind!='null']
            print(b,t,'null FA/1k mean %.4f'%n.fa_per_1000.mean(),'by phi',n.groupby('psi').fa_per_1000.mean().round(3).to_dict(),'F1 drift %.3f'%d.f1.mean(),'n',len(c), 'by kind',d.groupby('kind').f1.mean().round(3).to_dict())
        else:
            print(b,t,'F1 %.3f n %d'%(c.f1.mean(),len(c)),c.groupby('kind').f1.mean().round(3).to_dict())
