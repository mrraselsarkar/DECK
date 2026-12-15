import pandas as pd, numpy as np
d=pd.read_pickle('../results/devloop/r7e/all2.pkl')
d['nm']=d.n+d.m
base=~d.scr_keep
def rep(nm,state):
    dis=base&state
    a=d[dis]
    print(f"{nm:34s} realFP rem {((a.set=='real')&(a.lab=='FP')).sum():3d}/303  realTP lost {((a.set=='real')&(a.lab=='TP')).sum()}  wideTP lost {((a.set=='wide')&(a.lab=='TP')).sum():2d}/246  wideFP rem {((a.set=='wide')&(a.lab=='FP')).sum()}/15")
rep('screen only',d.age>=0)
for A in [1,1.5,2,2.5,3,4]:
    rep(f'age<={A}*(n+m)',d.age<=A*d.nm)
for A in [2,3,4]:
    for N in [4,6,8,10]:
        rep(f'nalarm>={N} & age<={A}nm',(d.nalarm>=N)&(d.age<=A*d.nm))
for N in [4,6,8,10,12]:
    rep(f'nalarm>={N}',(d.nalarm>=N))
for A in [2,3,4,6]:
    rep(f'med3<={A}nm',(d.med3<=A*d.nm))
    rep(f'med3<={A}nm&age<={A}nm',(d.med3<=A*d.nm)&(d.age<=A*d.nm))
    rep(f'min3<={A}nm&age<={A}nm',(d.min3<=A*d.nm)&(d.age<=A*d.nm))
