"""r7c: paired comparison of a devloop tag against DECK/Raw-MMD records on devreal (CPU bookkeeping)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from deck.metrics import evaluate
tag = sys.argv[1]; bench = sys.argv[2] if len(sys.argv) > 2 else "devreal"
rd = lambda f: [json.loads(l) for l in open(f)]
ref = [r for r in rd('../results/devloop/ref.jsonl') if r.get('bench') == bench]
new = rd(f'../results/devloop/{tag}.jsonl')
key = lambda r: (r['stream'], r['kind'], r['seed'])
def f1(r): return evaluate(r['alarms'], r['drifts'], r['T'], r['tol'])
D = {key(r): r for r in ref if r['det'] == 'DECK'}; M = {key(r): r for r in ref if r['det'] == 'Raw-MMD'}
N = {key(r): r for r in new if 'alarms' in r}
ks = sorted(k for k in N if k in D)
by = {}
for k in ks:
    by.setdefault(k[1], []).append((f1(N[k])['f1'], f1(D[k])['f1'], f1(M[k])['f1'], len(N[k]['alarms']), len(D[k]['alarms'])))
tot = np.array([v for l in by.values() for v in l]); print('n', len(ks))
print('mean F1 new %.3f DECK %.3f Raw %.3f | alarms new %d DECK %d' % (*tot[:, :3].mean(0), tot[:, 3].sum(), tot[:, 4].sum()))
for kd, l in by.items():
    a = np.array(l); print(kd, 'new %.3f DECK %.3f Raw %.3f' % tuple(a[:, :3].mean(0)))
d = tot[:, 0] - tot[:, 1]; print('vs DECK W/T/L', (d > 1e-9).sum(), (abs(d) <= 1e-9).sum(), (d < -1e-9).sum())
d = tot[:, 0] - tot[:, 2]; print('vs Raw  W/T/L', (d > 1e-9).sum(), (abs(d) <= 1e-9).sum(), (d < -1e-9).sum())
