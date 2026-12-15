import json,sys,collections
def load(tag):
    d=[]
    for l in open(f'../results/devloop/{tag}.jsonl'):
        r=json.loads(l)
        if r['bench']=='ardev': d.append(r)
    return d
for tag in sys.argv[1:]:
    g=collections.defaultdict(list)
    for r in load(tag):
        if r['kind']=='null': g['null'].append(1000*len(r['alarms'])/r['T'])
    print(tag, 'null FA/1000', sum(g['null'])/len(g['null']), 'n', len(g['null']))
