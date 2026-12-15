"""Trace of p and effect size s per test on devreal streams (diagnosis).  GPU via DECK3."""
import sys,json,os,pickle
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
from experiments import bench as B
from deck.var_v3 import DECK3
cfg=json.load(open('../results/devloop/r7_base_cfg.json'))[0]
out='../results/devloop/r7a_traces.pkl'
res=pickle.load(open(out,'rb')) if os.path.exists(out) else {}
for sp in B.stream_specs("devreal"):
    key=(sp['stream'],sp['kind'],sp['seed'])
    if key in res: continue
    X,y,d=B.load_stream('devreal',sp)
    det=DECK3(**cfg); det.relq=0.5; det.relk=1e-12
    al=det.run(X,None,seed=0)
    res[key]=dict(alarms=al,drifts=d,T=len(X),tr=det.trace_,alpha=det.alpha_,n=det.n_,m=det.m_,branch=det.branch_)
    pickle.dump(res,open(out,'wb')); print(key,len(al),flush=True)
