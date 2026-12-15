"""usage: r7d_same.py TAG BASETAG BENCH...  : per bench number of streams with identical alarms (tag vs base), of streams in tag"""
import json, sys, collections
tag, base = sys.argv[1], sys.argv[2]
def load(t):
    d = {}
    for l in open(f"../results/devloop/{t}.jsonl"):
        r = json.loads(l)
        if "error" in r: continue
        d[(r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]), r["cfg"] if t == tag else "")] = r["alarms"]
    return d
A = load(tag); Bm = {k[:5]: v for k, v in load(base).items()}
cnt = collections.defaultdict(lambda: [0, 0])
for k, v in A.items():
    if k[0] not in sys.argv[3:] and sys.argv[3:]: continue
    cnt[k[0]][0] += 1; cnt[k[0]][1] += (Bm.get(k[:5]) == v)
print({b: f"{s}/{n} identical" for b, (n, s) in cnt.items()})
