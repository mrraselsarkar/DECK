"""Sixth design round: selection of the configuration of the unresolved regime (development data alone).

Score of a configuration = mean of four group means of F1 over the regime-2 development realizations:
  real, wide gaps      devnatwide (16)
  real, narrow gaps    devnat (8)
  resampled            dev2, dev3 and devwide pooled (7)
  AR(1) drift          ardev drift streams (16)
so that no group dominates through its size.  The false alarms on the AR(1) null streams of the regime
are a constraint, not part of the score: a configuration is admissible when its count stays within the
upper 95% Poisson bound of the count allowed by the target.  CPU bookkeeping on small index arrays.

Usage (from code/): python experiments/r6_select.py TAG[,TAG2,...]
"""
import json
import os
import sys

import numpy as np
from scipy.stats import poisson, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
OUT = os.path.join(RES, "devloop")
REG = json.load(open(os.path.join(OUT, "regimes3.json")))
GROUPS = {"devnatwide": "wide", "devnat": "narrow", "dev2": "resamp", "dev3": "resamp", "devwide": "resamp"}
SHORT = {"filt": "f", "filt_keep": "", "filt_p": "p", "filt_ic": "ic", "lag": "lag", "step": "st", "relq": "q",
         "relk": "k", "relk0": "k0", "n0": "n", "m0": "m", "stats": "s", "filt_cap": "cap", "filt_gmin": "g",
         "relx": "x", "filt_gap": "gap", "veto": "veto", "vp": "", "vn": "vn", "vm": "vm", "vstep": "vs", "vq": "q",
         "vk": "k", "vk0": "k0", "vback": "bk"}
P0 = json.load(open(os.path.join(OUT, "r5_new_cfg.json")))[0]


def key(r):
    return (r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def lab(p):
    d = {k: v for k, v in (p.get("ld") or {}).items() if (P0.get("ld") or {}).get(k) != v}
    return ",".join(f"{SHORT.get(k, k)}{v}" for k, v in sorted(d.items()) if SHORT.get(k, k)) or "base"


runs = {}
for tag in sys.argv[1].split(","):
    for line in open(os.path.join(OUT, f"{tag}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or REG.get("|".join(str(x) for x in key(r))) != 2:
            continue
        runs.setdefault(lab(r["params"]), {})[key(r)] = r
tuned = json.load(open(os.path.join(RES, "tuned.json")))
for fn in ("devnatwide.jsonl", "ref.jsonl", os.path.join("..", "raw", "dev2__top.jsonl")):
    for line in open(os.path.join(OUT, fn), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or r.get("det") not in ("WB-MMD", "Raw-MMD", "Clock"):
            continue
        if "dev2__top" in fn:
            r["bench"] = "dev2"
            t = tuned.get(r["det"], {})
            if any(r["params"].get(k) != v for k, v in t.items() if not isinstance(v, dict)):
                continue
        if REG.get("|".join(str(x) for x in key(r))) == 2:
            runs.setdefault(r["det"], {})[key(r)] = r

base = runs["base"]


def f1(r):
    return evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])["f1"]


def grp(k):
    if k[0] == "ardev":
        return "null" if k[2] == "null" else "ar"
    return GROUPS[k[0]]


null_keys = [k for k in base if grp(k) == "null"]
allowed = sum(base[k]["T"] - 1200 for k in null_keys) / 20000.0
bound = int(poisson.ppf(0.95, allowed))
print(f"AR(1) null streams of the regime: {len(null_keys)}; alarms allowed by the target {allowed:.1f}, "
      f"upper 95% Poisson bound {bound}")
rows = []
for name, v in runs.items():
    g = {}
    for k, r in v.items():
        if grp(k) != "null" and k in base:
            g.setdefault(grp(k), []).append((f1(r), f1(base[k])))
    means = {a: np.mean([x[0] for x in L]) for a, L in g.items()}
    na = sum(len(v[k]["alarms"]) for k in null_keys if k in v) if all(k in v for k in null_keys) else None
    pairs = [x for L in g.values() for x in L]
    d = np.array([x[0] - x[1] for x in pairs])
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="zsplit").pvalue)
    complete = all(a in means for a in ("wide", "narrow", "resamp", "ar"))
    score = np.mean([means[a] for a in ("wide", "narrow", "resamp", "ar")]) if complete else np.nan
    rows.append((name, means, na, score, f"{int((d > 1e-9).sum())}/{int((np.abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}",
                 p, {a: len(L) for a, L in g.items()}))
rows.sort(key=lambda r: -(r[3] if np.isfinite(r[3]) else -1))
print(f"{'configuration':46s}{'wide':>7s}{'narrow':>7s}{'resamp':>7s}{'AR':>7s}{'score':>7s}{'null':>6s}{'ok':>4s}{'vs base W/T/L':>15s}{'p':>7s}")
for name, m, na, score, wtl, p, n in rows:
    print(f"{name[:46]:46s}" + "".join(f"{m.get(a, float('nan')):7.3f}" for a in ("wide", "narrow", "resamp", "ar"))
          + f"{score:7.3f}{(str(na) if na is not None else '--'):>6s}{('yes' if na is not None and na <= bound else ('--' if na is None else 'NO')):>4s}"
          + f"{wtl:>15s}{p:7.3f}")
print("group sizes:", rows[0][6])
