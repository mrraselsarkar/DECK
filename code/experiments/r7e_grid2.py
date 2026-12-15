import pandas as pd, numpy as np
d=pd.read_pickle('../results/devloop/r7e/all2.pkl')
wTP=d[(d.set=='wide')&(d.lab=='TP')]; rFP=d[(d.set=='real')&(d.lab=='FP')]; rTP=d[(d.set=='real')&(d.lab=='TP')]
f=lambda g,A,vk:((g.age<=A)&(g.scr_ratio<=vk)).sum()
for A in [2000,3000,4000,6000,1e9]:
    for vk in [1.5,2.0,3.0,5.0]:
        print('A',A,'vk',vk,'wideTP lost',f(wTP,A,vk),'realFP removed',f(rFP,A,vk),'realTP lost',f(rTP,A,vk))
