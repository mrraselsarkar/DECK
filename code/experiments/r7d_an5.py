"""null scale of adjacent-window effect from burn-in permutations; stream-level background level."""
import pickle, sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import bench as B
from experiments.r7d_rec import effect
from deck import gpu
res = pickle.load(open(sys.argv[1], "rb"))
out=[]
for r in res:
    X,y,dr = B.load_stream(r["bench"], r["spec"]); nb=r["nb"]
    Xs=np.asarray(X,float); mu=Xs[:nb].mean(0); sd=Xs[:nb].std(0); sd[sd<1e-8]=1
    Zb=gpu.to_dev((Xs[:nb]-mu)/sd); g=torch.Generator(device=Zb.device); g.manual_seed(1)
    s0=[]
    for _ in range(40):
        p=torch.randperm(nb,generator=g,device=Zb.device); Z=Zb[p]; s0.append(effect(Z[:800],Z[800:1200]))
    s0=np.array(s0); sb,ss=r["eff"][(800,400)]
    z=ss/s0.std()
    kind=r["spec"]["kind"]
    # median level over boundaries at several stream positions
    q=[np.median(z[sb<=x]) for x in (6000,12000,30000)]
    out.append((r["bench"],kind,r["spec"]["stream"],s0.mean(),s0.std(),np.median(z),np.mean(z>3),len(r["alarms"]),*q))
    print(*[f"{v:.3f}" if isinstance(v,float) else v for v in out[-1]], flush=True)
pickle.dump(out,open(sys.argv[1]+".lvl","wb"))
