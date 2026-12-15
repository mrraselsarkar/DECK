"""r7c diagnostic (devreal only): adjacent-window effect size around documented drifts vs elsewhere.
GPU (torch) for distances; CPU for bookkeeping."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from deck import gpu
from experiments import devreal as V
def eff(Z, n, m, step, start):
    out=[]
    c=start+n
    while c+m<=len(Z):
        P=gpu.to_dev(Z[c-n:c+m]); D=gpu.sq_dists_t(P); h=gpu.median_offdiag_t(D)
        K=torch.exp(-D/h); a=K[:n,:n]; b=K[n:,n:]; x=K[:n,n:]
        s=(a.sum()-a.diag().sum())/(n*(n-1))+(b.sum()-b.diag().sum())/(m*(m-1))-2*x.mean()
        out.append((c,float(s))); c+=step
    return out
for sp in V.specs():
    if sp['seed']!=0: continue
    X,y,d=V.load(sp); X=X.astype(np.float64)
    mu=X[:1200].mean(0); sd=X[:1200].std(0); sd[sd<1e-8]=1; Z=(X-mu)/sd
    e=eff(Z,400,400,200,1200); c=np.array([a for a,_ in e]); s=np.array([b for _,b in e])
    near=np.zeros(len(c),bool)
    for nu in d: near|=(np.abs(c-nu)<=600)
    q=np.quantile(s[~near],[.5,.85,.95]) if (~near).sum()>5 else [np.nan]*3
    pk=[float(s[np.abs(c-nu)<=600].max()) if (np.abs(c-nu)<=600).any() else np.nan for nu in d]
    print(sp['stream'],sp['kind'],'bg q50/85/95 %.4f %.4f %.4f'%tuple(q),'peaks at drifts',['%.4f'%p for p in pk],'ratio to q85',['%.1f'%(p/q[1]) for p in pk], flush=True)
