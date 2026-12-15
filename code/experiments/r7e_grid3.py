import pandas as pd, numpy as np
d=pd.read_pickle('../results/devloop/r7e/all3.pkl')
oth=d[(d.set!='real')&(d.lab=='TP')]; rFP=d[(d.set=='real')&(d.lab=='FP')]; rTP=d[(d.set=='real')&(d.lab=='TP')]
oF=d[(d.set!='real')&(d.lab=='FP')]
print('screen only: otherTP lost',(oth.scr_ratio<=1.5).sum(),'/',len(oth),'otherFP removed',(oF.scr_ratio<=1.5).sum(),'realFP removed',(rFP.scr_ratio<=1.5).sum(),'/',len(rFP),'realTP lost',(rTP.scr_ratio<=1.5).sum())
f=lambda g,N,A,vk:((g.nprev>=N)&(g.age<=A)&(g.scr_ratio<=vk)).sum()
print('N A vk : otherTP lost | realFP removed | realTP lost')
for N in [4,6,8,10,12,15]:
  for A in [4000,1e9]:
    for vk in [1.5,3.0]:
        print(N,int(min(A,99999)),vk,':',f(oth,N,A,vk),'|',f(rFP,N,A,vk),'|',f(rTP,N,A,vk))
print(d[d.set!='real'].groupby('set').nprev.describe())
