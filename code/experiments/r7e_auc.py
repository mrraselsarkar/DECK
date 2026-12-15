import pandas as pd, numpy as np
d=pd.read_pickle('../results/devloop/r7e/all.pkl')
d['age_rel']=d.age/(d.n+d.m)
d['logeRC']=np.log10(d.e_RC.clip(lower=1e-6)); d['logt']=np.log10(d.t_last.clip(lower=0.1))
d['pathlen']=d.npath
cols=['e_RC','e_adj','e_pre','e_lag2','e_Rh','e_Ch','e_prev','age','age_rel','scr_ratio','r_lag2','r_Rh','r_Ch','r_prev','r_adj','r_pre','npath','nlow','p_prev3','t_prev','t_last','t_first','nprev','logeRC']
pos=d[(d.lab=='TP')]; neg=d[(d.lab=='FP')&(d.set=='real')]
negw=d[(d.lab=='FP')&(d.set=='wide')]
from scipy.stats import mannwhitneyu
def auc(a,b):
    a=a.dropna();b=b.dropna()
    return mannwhitneyu(a,b).statistic/(len(a)*len(b))
print('AUC (TP, all)  vs real FP | wide-TP-disc vs real FP | TP disc+kept wide vs real FP-kept')
for c in cols:
    print(f"{c:10s} {auc(pos[c],neg[c]):.3f} {auc(d[(d.set=='wide')&(d.lab=='TP')&(~d.scr_keep)][c],neg[c]):.3f}  {auc(pos[c],d[(d.lab=='FP')&(d.set=='real')&d.scr_keep][c]):.3f}")
