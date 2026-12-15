import pandas as pd, numpy as np
d=pd.read_pickle('../results/devloop/r7e/all.pkl')
x=d[~d.scr_keep]
for nm,g in x.groupby(['set','lab']):
    print(nm,len(g),np.percentile(g.age,[0,10,25,50,75,90,100]).astype(int), 'n+m',int((g.n+g.m).median()))
