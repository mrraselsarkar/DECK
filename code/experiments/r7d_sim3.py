import sys; sys.path.insert(0,"experiments")
from r7d_sim import *
groups = {b: load(b) for b in ("devreal", "heldout", "dev2", "devnat", "devwide")}
for vk in (1.5, 2.0, 3.0):
    E = {b: [(st["kind"], events(st, vk)) for st in v] for b, v in groups.items()}
    for Ls in (2000, 2400, 2800, 3200, 3600, 4000, 5000):
        line = []
        for b, v in E.items():
            fp = tp = nfp = ntp = 0
            for kind, ev in v:
                for L, sharp, lab in ev:
                    rem = (L <= Ls) and not sharp
                    if lab: ntp += 1; tp += rem
                    else: nfp += 1; fp += rem
            line.append(f"{b} FP-{fp}/{nfp} TP-{tp}/{ntp}")
        print(f"vk={vk} Ls={Ls}: " + " | ".join(line))
