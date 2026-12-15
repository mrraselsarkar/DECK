import pandas as pd, numpy as np
from scipy.stats import mannwhitneyu
R='../results/devloop/r7e/'
parts=[]
for nm,f in (('real','ana_devreal'),('wide','ana_devwide'),('held','ana_heldout'),('dev2','ana_dev2')):
    a=pd.read_pickle(R+f+'.pkl'); a['set']=nm; parts.append(a)
d=pd.concat(parts,ignore_index=True)
d['lab']=d.label.replace({'RED':'FP'})
d['sid']=d.set+d.stream+d.kind+d.psi.astype(str)+d.seed.astype(str)
d=d.sort_values(['sid','c']).reset_index(drop=True)
g=d.groupby('sid')
d['npath']=d.ps.apply(len)
def f_last(t,k):
    t=[x for x in t if x==x]
    return t[-k] if len(t)>=k else np.nan
d['t_last']=d.ts.apply(lambda t:np.nanmax(t[-2:]))
d['t_m3']=d.ts.apply(lambda t:f_last(t,3))
d['jump']=d.t_last-d.t_m3
d['t_min2']=d.ts.apply(lambda t:np.nanmin(t[-2:]))
d['logp_m3']=d.ps.apply(lambda p:np.log10(max(p[-3],1e-4)) if len(p)>=3 else np.nan)
d['tmax_prev']=d.ts.apply(lambda t:np.nanmax(t[:-2]) if len(t)>2 else np.nan)
d['tmean_prev']=d.ts.apply(lambda t:np.nanmean(t[:-2]) if len(t)>2 else np.nan)
d['t_ratio']=d.t_last/d.tmean_prev.clip(lower=0.3)
d['e_RC_over_n']=d.e_RC
d['r_adjRC']=d.e_adj/d.e_RC.clip(lower=1e-6)
d['r_Ch']=d.e_Ch/d.e_RC.clip(lower=1e-6)
d['t_over_e']=d.t_last/d.e_RC.clip(lower=1e-5)
d['e_pre_over_RC']=d.e_pre/d.e_RC.clip(lower=1e-6)
d['nprev']=d.nalarm
d['gain_RCab']=d.e_RCb/d.e_RCa.clip(lower=1e-6)
d.to_pickle(R+'all3.pkl')
tp=d[(d.lab=='TP')&(~d.scr_keep)&(d.set!='real')]
fp=d[(d.lab=='FP')&(d.set=='real')&(~d.scr_keep)]
tpk=d[(d.lab=='TP')&(d.scr_keep)]
fpk=d[(d.lab=='FP')&(d.set=='real')&(d.scr_keep)]
print(len(tp),len(fp),len(tpk),len(fpk))
def auc(a,b):
    a=a.dropna();b=b.dropna()
    return mannwhitneyu(a,b).statistic/(len(a)*len(b))
cols=['e_RC','e_adj','e_pre','e_lag2','e_Rh','e_Ch','e_prev','age','scr_ratio','npath','t_last','t_m3','jump','t_min2','logp_m3','tmax_prev','tmean_prev','t_ratio','r_adjRC','r_Ch','t_over_e','e_pre_over_RC','nprev','gain_RCab']
print('feature  AUC(discarded TP vs discarded real FP)  AUC(all-TP vs real FP-all)')
for c in cols:
    print(f"{c:14s} {auc(tp[c],fp[c]):.3f} {auc(d[d.lab=='TP'][c],d[(d.lab=='FP')&(d.set=='real')][c]):.3f}  med tp {tp[c].median():.4g} fp {fp[c].median():.4g}")
