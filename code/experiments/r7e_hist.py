import pandas as pd, numpy as np
from scipy.stats import mannwhitneyu
d=pd.read_pickle('../results/devloop/r7e/all.pkl')
d['sid']=d.set+d.stream+d.kind+d.psi.astype(str)+d.seed.astype(str)
d=d.sort_values(['sid','c']).reset_index(drop=True)
g=d.groupby('sid')
d['prev_age']=g.age.shift(1); d['prev2_age']=g.age.shift(2); d['prev3_age']=g.age.shift(3)
d['med3']=d[['prev_age','prev2_age','prev3_age']].median(axis=1)
d['min3']=d[['prev_age','prev2_age','prev3_age']].min(axis=1)
d['prev_keep']=g.scr_keep.shift(1)
d['nstale_prev']=0
# consecutive previous short ages (<= 2.5*(n+m))
res=[]
for sid,gg in d.groupby('sid'):
    run=0
    for i,(a,nm) in enumerate(zip(gg.age,gg.n+gg.m)):
        res.append((gg.index[i],run))
        run=run+1 if a<=2.5*nm else 0
r=dict(res); d['run_short']=pd.Series(r)
d['age_x']=d.age/(d.n+d.m)
d['ratio_prev']=d.age/d.prev_age
d.to_pickle('../results/devloop/r7e/all2.pkl')
def auc(a,b):
    a=a.dropna();b=b.dropna()
    return mannwhitneyu(a,b).statistic/(len(a)*len(b))
pos=d[(d.lab=='TP')]; negr=d[(d.lab=='FP')&(d.set=='real')]; wd=d[(d.set=='wide')&(d.lab=='TP')&(~d.scr_keep)]
for c in ['age','prev_age','med3','min3','run_short','nalarm','ratio_prev']:
    print(c, f"{auc(pos[c],negr[c]):.3f} {auc(wd[c],negr[c]):.3f}", 'medians', pos[c].median(), negr[c].median(), wd[c].median())
print(d[(d.lab=='TP')&(d.set=='wide')&(~d.scr_keep)][['stream','kind','psi','age','prev_age','min3','run_short','nalarm','prev_keep','scr_ratio']])
