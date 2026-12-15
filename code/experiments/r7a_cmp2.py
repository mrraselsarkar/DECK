import sys,os,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
from experiments import devloop as L
from deck.metrics import evaluate
def rec(path,bench,det=None):
    out={}
    for l in open(path):
        r=json.loads(l)
        if r.get('bench')==bench and (det is None or r['det']==det): out[(r['stream'],r['kind'],r['seed'])]=r
    return out
a=rec(os.path.join(L.OUT,sys.argv[1]+'.jsonl'),'devreal')
b=rec(os.path.join(L.OUT,'ref.jsonl'),'devreal','DECK')
for k in sorted(a):
    ra,rb=a[k],b[k]; ea=evaluate(ra['alarms'],ra['drifts'],ra['T'],ra['tol']); eb=evaluate(rb['alarms'],rb['drifts'],rb['T'],rb['tol'])
    print(k,'na %d->%d'%(len(rb['alarms']),len(ra['alarms'])),'f1 %.3f->%.3f'%(eb['f1'],ea['f1']),'drifts',ra['drifts'] if len(ra['drifts'])<4 else '', 'regime',ra.get('branch'))
