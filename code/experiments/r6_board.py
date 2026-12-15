"""Board of the sixth design round (development data alone): candidates for the unresolved regime.

Rows: the configurations of a devloop tag, labelled by the difference of their ``ld`` entry (or of the
whole configuration) to the first configuration of the tag, and the tuned WB-MMD, Raw-MMD and Clock
on the same realizations.  Columns per development set: mean F1 over the realizations of the chosen
burn-in regimes; then precision, recall, false alarms per 1,000 samples and alarm and hit counts
pooled over the sets with drifts; for the AR(1) null streams the false alarms per 1,000 samples.
CPU bookkeeping on small index arrays.

Usage (from code/): python experiments/r6_board.py TAG[,TAG2,...] [--regime 2] [--sets a,b,...]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
OUT = os.path.join(RES, "devloop")
ap = argparse.ArgumentParser()
ap.add_argument("tags")
ap.add_argument("--regime", default="2")
ap.add_argument("--sets", default="devnatwide,devnat,dev2,devwide,ardev")
ap.add_argument("--refs", default="WB-MMD,Raw-MMD,Clock")
a = ap.parse_args()
REG = json.load(open(os.path.join(OUT, "regimes3.json")))
regs = [int(x) for x in a.regime.split(",")]
SETS = a.sets.split(",")


def key(r):
    return (r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def ok(k):
    return REG.get("|".join([k[0], k[1], k[2], k[3], str(k[4])])) in regs and k[0] in SETS


def lab(p, p0):
    d = {k: v for k, v in (p.get("ld") or {}).items() if (p0.get("ld") or {}).get(k) != v}
    d.update({k: v for k, v in p.items() if k not in ("ld", "dep") and p0.get(k) != v and k != "arl0"})
    d.update({"dep." + k: v for k, v in (p.get("dep") or {}).items() if (p0.get("dep") or {}).get(k) != v})
    for k in [k for k in (p0.get("ld") or {}) if k not in (p.get("ld") or {})]:
        d["-" + k] = ""
    short = {"filt": "f", "filt_keep": "", "filt_p": "p", "filt_ic": "ic", "lag": "lag", "step": "st", "relq": "q",
             "relk": "k", "relk0": "k0", "n0": "n", "m0": "m", "stats": "s", "arl0": "A", "filt_cap": "cap"}
    return ",".join(f"{short.get(k, k)}{v}" for k, v in sorted(d.items()) if short.get(k, k)) or "base"


runs, order = {}, []
for tag in a.tags.split(","):
    p0 = None
    for line in open(os.path.join(OUT, f"{tag}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r:
            continue
        if p0 is None:
            p0 = json.load(open(os.path.join(OUT, "r5_new_cfg.json")))[0]
        name = lab(r["params"], p0)
        if name not in runs:
            order.append(name)
        if ok(key(r)):
            runs.setdefault(name, {})[key(r)] = r
refs = {}
for fn in ("devnatwide.jsonl", "ref.jsonl", os.path.join("..", "raw", "dev2__top.jsonl")):
    path = os.path.join(OUT, fn)
    if not os.path.exists(path):
        continue
    tuned = json.load(open(os.path.join(RES, "tuned.json")))
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or r.get("det") not in a.refs.split(","):
            continue
        r.setdefault("bench", "dev2")
        if "dev2__top" in fn:
            r["bench"] = "dev2"
            t = tuned.get(r["det"], {})
            if any(r["params"].get(k) != v for k, v in t.items() if not isinstance(v, dict)):
                continue
        if ok(key(r)):
            refs.setdefault(r["det"], {})[key(r)] = r
for d in a.refs.split(","):
    if d in refs:
        runs[d] = refs[d]
        order.append(d)

base = runs[order[0]]
print("realizations per set (first configuration): " +
      ", ".join(f"{s} {sum(k[0] == s for k in base)}" for s in SETS))
hdr = f"{'configuration':44s}" + "".join(f"{s[:10]:>11s}" for s in SETS if s != "ardev")
hdr += f"{'AR drift':>9s}{'AR null FA':>11s}{'mean':>7s} |{'prec':>6s}{'rec':>6s}{'FA/1k':>7s}{'alarms':>7s}{'hits':>6s}{'vs base W/T/L':>15s}{'p':>7s}"
print(hdr)
for name in order:
    v = runs[name]
    cells, means, f_all, b_all = [], [], [], []
    ev_pool = []
    for s in SETS:
        if s == "ardev":
            continue
        ks = sorted(k for k in base if k[0] == s and k in v)
        if not ks:
            cells.append(f"{'--':>11s}")
            continue
        e = [evaluate(v[k]["alarms"], v[k]["drifts"], v[k]["T"], v[k]["tol"]) for k in ks]
        ev_pool += e
        f = np.mean([x["f1"] for x in e])
        means.append(f)
        f_all += [x["f1"] for x in e]
        b_all += [evaluate(base[k]["alarms"], base[k]["drifts"], base[k]["T"], base[k]["tol"])["f1"] for k in ks]
        cells.append(f"{f:8.3f}/{len(ks):<2d}")
    ard = sorted(k for k in base if k[0] == "ardev" and k[2] != "null" and k in v)
    arn = sorted(k for k in base if k[0] == "ardev" and k[2] == "null" and k in v)
    if ard:
        e = [evaluate(v[k]["alarms"], v[k]["drifts"], v[k]["T"], v[k]["tol"]) for k in ard]
        ev_pool += e
        fd = np.mean([x["f1"] for x in e])
        means.append(fd)
        f_all += [x["f1"] for x in e]
        b_all += [evaluate(base[k]["alarms"], base[k]["drifts"], base[k]["T"], base[k]["tol"])["f1"] for k in ard]
        cells.append(f"{fd:9.3f}")
    else:
        cells.append(f"{'--':>9s}")
    if arn:
        fa = 1000.0 * sum(len(v[k]["alarms"]) for k in arn) / sum(v[k]["T"] - 1200 for k in arn)
        cells.append(f"{fa:8.3f}/{sum(len(v[k]['alarms']) for k in arn):<2d}")
    else:
        cells.append(f"{'--':>11s}")
    d = np.asarray(f_all) - np.asarray(b_all)
    p = 1.0 if (len(d) == 0 or np.allclose(d, 0)) else float(wilcoxon(d, zero_method="zsplit").pvalue)
    wtl = f"{int((d > 1e-9).sum())}/{int((np.abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}"
    print(f"{name[:44]:44s}" + "".join(cells) + f"{np.mean(means) if means else float('nan'):7.3f} |"
          f"{np.mean([x['precision'] for x in ev_pool]):6.2f}{np.mean([x['recall'] for x in ev_pool]):6.2f}"
          f"{np.mean([x['fa_per_1000'] for x in ev_pool]):7.3f}{sum(x['n_alarms'] for x in ev_pool):7d}"
          f"{sum(x['detected'] for x in ev_pool):6d}{wtl:>15s}{p:7.3f}")
# regimes after the filter and filter orders, per configuration
for name in order:
    v = runs[name]
    b2 = [r.get("branch2") for r in v.values() if r.get("branch2") is not None]
    if b2 and any(r.get("pfilt") for r in v.values()):
        pf = [r.get("pfilt") for r in v.values()]
        print(f"{name[:44]:44s} regime after filter: " + ", ".join(f"{int(x)}: {b2.count(x)}" for x in sorted(set(b2)))
              + f"; filter order median {np.median(pf):.0f} max {max(pf):.0f}")
