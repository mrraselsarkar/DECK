import pandas as pd, numpy as np
from scipy import stats
a=pd.read_pickle('../results/devloop/r7e/ana_devreal.pkl'); a['set']='real'
b=pd.read_pickle('../results/devloop/r7e/ana_devwide.pkl'); b['set']='wide'
d=pd.concat([a,b],ignore_index=True)
d['lab']=d.label.replace({'RED':'FP'})
d['r_lag2']=d.e_lag2/d.e_adj.clip(lower=1e-6)
d['r_Rh']=d.e_Rh/d.e_RC.clip(lower=1e-6); d['r_Ch']=d.e_Ch/d.e_RC.clip(lower=1e-6); d['r_prev']=d.e_prev/d.e_RC.clip(lower=1e-6)
d['r_adj']=d.e_adj/d.e_RC.clip(lower=1e-6); d['r_pre']=d.e_pre/d.e_RC.clip(lower=1e-6)
d['npath']=d.ps.apply(len)
d['nlow']=d.ps.apply(lambda p:sum(q<0.2 for q in p[:-2]))
d['p_prev3']=d.ps.apply(lambda p:np.mean(np.log10(np.clip(p[:-2],1e-4,1))) if len(p)>2 else 0)
d['t_prev']=d.ts.apply(lambda p:np.nanmean(p[:-2]) if len(p)>2 else np.nan)
d['t_last']=d.ts.apply(lambda p:np.nanmax(p[-2:]))
d['t_first']=d.ts.apply(lambda p:np.nanmean(p[:max(1,len(p)//2)]))
d['nprev']=d.nalarm
d.to_pickle('../results/devloop/r7e/all.pkl')
G={'wide_TP_disc':d[(d.set=='wide')&(d.lab=='TP')&(~d.scr_keep)],'wide_TP_kept':d[(d.set=='wide')&(d.lab=='TP')&(d.scr_keep)],'wide_FP':d[(d.set=='wide')&(d.lab=='FP')],'real_FP_disc':d[(d.set=='real')&(d.lab=='FP')&(~d.scr_keep)],'real_FP_kept':d[(d.set=='real')&(d.lab=='FP')&d.scr_keep],'real_TP':d[(d.set=='real')&(d.lab=='TP')]}
cols=['e_RC','e_adj','e_pre','e_lag2','e_Rh','e_Ch','e_prev','age','scr_ratio','r_lag2','r_Rh','r_Ch','r_prev','r_adj','r_pre','npath','nlow','p_prev3','t_prev','t_last','t_first','nprev']
pd.set_option('display.width',300); pd.set_option('display.max_columns',20); pd.set_option('display.float_format',lambda x:f'{x:.4g}')
print(pd.DataFrame({k:v[cols].median() for k,v in G.items()}))
print({k:len(v) for k,v in G.items()})
