import json,sys,os
sys.path.insert(0,'.')
from deck.metrics import evaluate
def load(tag,bench):
    d={}
    for l in open(f'../results/devloop/{tag}.jsonl'):
        r=json.loads(l)
        if r['bench']==bench: d[(r['stream'],r['kind'],str(r['psi']),r['seed'])]=r
    return d
def f1(r): return evaluate(r['alarms'],r['drifts'],r['T'],r['tol'])['f1']
b=load(sys.argv[1],sys.argv[3]); c=load(sys.argv[2],sys.argv[3])
n=0; same=0; tot=0
for k in b:
    if k in c:
        tot+=1
        if b[k]['alarms']==c[k]['alarms']: same+=1; continue
        print(k, round(f1(b[k]),3),'->',round(f1(c[k]),3), 'alarms',len(b[k]['alarms']),len(c[k]['alarms']))
print('identical alarms',same,'of',tot)
