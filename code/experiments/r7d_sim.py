"""Offline model of the activation rule on the event sequence of the current DECK (refresh restarts)."""
import json, sys, os, pickle, numpy as np, collections
R = "../results/"
reg_recs = {}
for l in open(R + "devloop/r7_base.jsonl"):
    r = json.loads(l)
    if "error" in r: continue
    reg_recs[(r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))] = r
rd = {}
for r in pickle.load(open(R + "r7d/rec_devreal.pkl", "rb")):
    sp = r["spec"]; rd[("devreal", sp["stream"], sp["kind"], str(sp["psi"]), int(sp["seed"]))] = dict(alarms=r["alarms"], drifts=r["drifts"], tol=2000)
def load(bench):
    out = []
    f = R + f"r7d/lvl_{bench}.pkl"
    if not os.path.exists(f): return out
    for r in pickle.load(open(f, "rb")):
        sp = r["spec"]; k = (bench, sp["stream"], sp["kind"], str(sp["psi"]), int(sp["seed"]))
        rec = rd.get(k) or reg_recs.get(k)
        if rec is None: continue
        out.append(dict(key=k, b=r["b"], s=r["s"], alarms=rec["alarms"], drifts=rec["drifts"], tol=rec["tol"], kind=sp["kind"]))
    return out
def events(st, vk=1.5, vq=0.85, k0=8, n=800, m=400, vn=800, step=100):
    b, s = st["b"], st["s"]
    flag = np.zeros(len(s), bool)
    for i in range(k0, len(s)):
        flag[i] = s[i] > vk * max(0.0, np.quantile(s[:i], vq))
    fb = b[flag]
    ev = []; t = 1200; used = set()
    for a in st["alarms"]:
        c2 = a - m + 1; c1 = c2 - m
        lo = t + vn - 1
        ok1 = np.any((fb > max(c1 - m, lo)) & (fb <= c1)); ok2 = np.any((fb > max(c2 - m, lo)) & (fb <= c2))
        lab = 0
        for d in sorted(st["drifts"]):
            if d not in used and d <= a <= d + st["tol"]: used.add(d); lab = 1; break
        ev.append((a - t, ok1 and ok2, lab)); t = a + 1
    return ev
def simulate(ev, K, Ls, leak=False):
    cnt = 0; res = []
    for L, sharp, lab in ev:
        active = cnt >= K
        res.append((active and not sharp, lab))
        irrelevant = (not sharp) and L <= Ls
        if leak: cnt = cnt + 1 if irrelevant else max(0, cnt - 1)
        else: cnt = cnt + 1 if irrelevant else 0
    return res
if __name__ == "__main__":
    groups = {b: load(b) for b in ("devreal", "heldout", "dev2", "devnat", "devwide", "dev3", "devnatwide")}
    for vk in (1.5, 3.0):
        E = {b: [(st["kind"], events(st, vk)) for st in v] for b, v in groups.items()}
        for K in (2, 3, 4):
            for Ls in (2800, 3600, 5000):
                for leak in (False, True):
                    line = []
                    for b, v in E.items():
                        fp = tp = nfp = ntp = 0
                        for kind, ev in v:
                            for rem, lab in simulate(ev, K, Ls, leak):
                                if lab: ntp += 1; tp += rem
                                else: nfp += 1; fp += rem
                        line.append(f"{b} FPrem {fp}/{nfp} TPrem {tp}/{ntp}")
                    print(f"vk={vk} K={K} Ls={Ls} leak={int(leak)}: " + " | ".join(line))
