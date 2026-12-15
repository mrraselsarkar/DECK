import sys; sys.path.insert(0,"experiments")
from r7d_sim import *
groups = {b: load(b) for b in ("devreal", "heldout", "dev2", "devnat", "devwide", "dev3", "devnatwide")}
for vk in (1.5, 2.0, 3.0):
    E = {b: [(st["kind"], events(st, vk)) for st in v] for b, v in groups.items()}
    for K in (0, 1):
        for Ls in (2200, 2600, 3000, 3500, 4500):
            line = []
            for b, v in E.items():
                if not v: continue
                fp = tp = nfp = ntp = 0
                for kind, ev in v:
                    for rem, lab in simulate(ev, K, Ls, False):
                        if lab: ntp += 1; tp += rem
                        else: nfp += 1; fp += rem
                line.append(f"{b} FP-{fp}/{nfp} TP-{tp}/{ntp}")
            print(f"vk={vk} K={K} Ls={Ls}: " + " | ".join(line))
