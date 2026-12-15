"""Development-data evidence behind the sixth design round (relevance screen of the unresolved regime).

Companion of experiments/deck_final.py (fifth round).  One summary file with

1. the selection score of the round: mean F1 per group of regime-2 development realizations (real
   streams with wide gaps, real streams with narrow gaps, resampled streams, AR(1) drift streams) for the
   look-5 design, the final design and the tuned WB-MMD, Raw-MMD and Clock, with the alarms on the
   AR(1) null streams of the regime and the count allowed by the target;
2. the fresh AR(1) null streams (seeds 60-99, phi = 0.9 and 0.95) for the look-5 and the final design;
3. the final design on the 94 tuning realizations (held-out, development, native-order development),
   the wide-spacing development benchmark and the AR(1) development streams, with a check that every
   realization outside regime 2 has the alarms of the look-5 design;
4. the wide-gap native-order development benchmark (bench "devnatwide", 28 streams): the final design,
   the look-5 design and the 14 baselines (read from results/summary_devnatwide.json);
5. the number of configurations scored in the round.

No test stream is read.  Output: results/summary_deck_r6.json and a printed report.
CPU bookkeeping on small index arrays (alarm and change indices); the detector runs that produced the
records were on the GPU.

Usage (from code/): python experiments/deck_r6.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import poisson, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate, null_summary  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
OUT = os.path.join(RES, "devloop")
REG = json.load(open(os.path.join(OUT, "regimes3.json")))
FINAL = json.load(open(os.path.join(OUT, "r6_new_cfg.json")))[0]
LOOK5 = json.load(open(os.path.join(OUT, "r5_new_cfg.json")))[0]
WB = {"arl0": 20000.0, "l": "auto", "m0": 400, "n0": 1000}
GROUPS = {"devnatwide": "wide", "devnat": "narrow", "dev2": "resamp", "dev3": "resamp", "devwide": "resamp"}
ORDER = ("wide", "narrow", "resamp", "ar")
TARGET = 20000.0
BURN = 1200


def read(fn):
    for line in open(os.path.join(OUT, fn), encoding="utf-8"):
        r = json.loads(line)
        if "error" not in r:
            yield r


def key(r):
    return (r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def regime(k):
    return REG.get("|".join(str(x) for x in k))


def ev(r):
    return evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])


def score(rows):
    e = [ev(r) for r in rows]
    return dict(n=len(rows), f1=float(np.mean([x["f1"] for x in e])),
                precision=float(np.mean([x["precision"] for x in e])), recall=float(np.mean([x["recall"] for x in e])),
                fa=float(np.mean([x["fa_per_1000"] for x in e])),
                delay=float(np.nanmedian([x["median_delay"] for x in e])))


def first_share(rows):
    """Pooled share of alarm-to-alarm intervals that end at the first test after the restart."""
    num = den = 0
    for r in rows:
        al = np.sort(np.asarray(r["alarms"], dtype=np.int64))
        if al.size > 1 and r.get("n") and r.get("m"):
            j = np.round((np.diff(al) - r["n"]) / r["m"])
            num += int(np.sum(j <= 1))
            den += int(j.size)
    return dict(first=num, intervals=den, share=num / den if den else float("nan"))


def own_timer(rows):
    """Mean F1 of a data-blind timer whose period is the detector's restart cycle n + m."""
    f = []
    for r in rows:
        P = int(r["n"] + r["m"])
        f.append(evaluate(np.arange(BURN + P - 1, r["T"], P), r["drifts"], r["T"], r["tol"])["f1"])
    return float(np.mean(f))


def paired(A, B, ks):
    d = np.array([ev(A[k])["f1"] - ev(B[k])["f1"] for k in ks])
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="zsplit").pvalue)
    return dict(win=int(np.sum(d > 1e-9)), tie=int(np.sum(np.abs(d) <= 1e-9)), loss=int(np.sum(d < -1e-9)), p=p)


def grp(k):
    if k[0] == "ardev":
        return "null" if k[2] == "null" else "ar"
    return GROUPS[k[0]]


S = {}

# ---- 1: selection score on the regime-2 development realizations ---------------------------------
runs = {"look5": {}, "final": {}}
for r in read("r6h.jsonl"):
    k = key(r)
    if regime(k) != 2:
        continue
    ld = r["params"].get("ld")
    if ld == FINAL["ld"]:
        runs["final"][k] = r
    elif ld == LOOK5["ld"]:
        runs["look5"][k] = r
tuned = json.load(open(os.path.join(RES, "tuned.json")))
for fn in ("devnatwide.jsonl", "ref.jsonl", os.path.join("..", "raw", "dev2__top.jsonl")):
    for r in read(fn):
        if r.get("det") not in ("WB-MMD", "Raw-MMD", "Clock"):
            continue
        if "dev2__top" in fn:
            r["bench"] = "dev2"
            if any(r["params"].get(a) != v for a, v in tuned.get(r["det"], {}).items() if not isinstance(v, dict)):
                continue
        if regime(key(r)) == 2:
            runs.setdefault(r["det"], {})[key(r)] = r
base = runs["look5"]
null_keys = sorted(k for k in base if grp(k) == "null")
allowed = sum(base[k]["T"] - BURN for k in null_keys) / TARGET
bound = int(poisson.ppf(0.95, allowed))
S["selection"] = dict(null_streams=len(null_keys), null_allowed=allowed, null_bound=bound, rows={})
print(f"== selection score, regime-2 development realizations; AR(1) null streams {len(null_keys)}, "
      f"alarms allowed {allowed:.1f}, upper 95% Poisson bound {bound}")
for name in ("look5", "final", "WB-MMD", "Raw-MMD", "Clock"):
    v = runs[name]
    g = {}
    for k, r in v.items():
        if grp(k) != "null" and k in base:
            g.setdefault(grp(k), []).append(k)
    means = {a: (float(np.mean([ev(v[k])["f1"] for k in g[a]])) if g.get(a) else float("nan")) for a in ORDER}
    ks = [k for a in ORDER for k in g.get(a, [])]
    row = dict(groups=means, n={a: len(g.get(a, [])) for a in ORDER}, score=float(np.mean([means[a] for a in ORDER])),
               null_alarms=(int(sum(len(v[k]["alarms"]) for k in null_keys)) if all(k in v for k in null_keys) else None),
               vs_look5=paired(v, base, ks),
               real=score([v[k] for a in ("wide", "narrow") for k in g.get(a, [])]))
    S["selection"]["rows"][name] = row
    print(f"  {name:8s} " + " ".join(f"{a} {means[a]:.3f}" for a in ORDER) + f" | score {row['score']:.3f} | null alarms "
          f"{row['null_alarms']} | vs look 5 {row['vs_look5']} | n {row['n']}")

# ---- 2: fresh AR(1) null streams ------------------------------------------------------------------
S["fresh_null"] = {}
print("== fresh AR(1) null streams, seeds 60-99")
for tag, name in (("r6old", "look5"), ("r6veto", "final")):
    out = {}
    for r in read(os.path.join("r2", "nullcheck.jsonl")):
        if r.get("tag") != tag:
            continue
        d = out.setdefault(f"{r['psi']:g}", dict(streams=0, alarms=0, samples=0))
        d["streams"] += 1
        d["alarms"] += len(r["alarms"])
        d["samples"] += r["T"] - BURN
    for d in out.values():
        d["allowed"] = d["samples"] / TARGET
        d["bound"] = int(poisson.ppf(0.95, d["allowed"]))
    S["fresh_null"][name] = out
    print(f"  {name:6s} " + " | ".join(f"phi {p}: {d['alarms']} alarms on {d['streams']} streams, allowed "
                                      f"{d['allowed']:.1f}, bound {d['bound']}" for p, d in sorted(out.items())))

# ---- 3: all development sets, final against look 5 -------------------------------------------------
print("== tuning sets (narrow spacing of the changes)")
S["tuning"] = {}
allN, allF, allW = [], [], []
same = diff = 0
for bench, wbfile in (("heldout", "../raw/heldout__grid.jsonl"), ("dev2", "../raw/dev2__top.jsonl"),
                      ("devnat", "ref.jsonl")):
    N = {key(r): r for r in read("r6_new.jsonl") if r["bench"] == bench}
    F = {key(r): r for r in read("r5_new.jsonl") if r["bench"] == bench}
    W = {}
    for r in read(wbfile):
        if r.get("det") == "WB-MMD" and r.get("bench", bench) == bench and all(r["params"].get(a) == v for a, v in WB.items()):
            r["bench"] = bench
            W[key(r)] = r
    ks = sorted(set(N) & set(F) & set(W))
    for k in ks:
        if int(N[k]["branch"]) != 2:
            ok = list(N[k]["alarms"]) == list(F[k]["alarms"])
            same += ok
            diff += not ok
    S["tuning"][bench] = dict(final=score([N[k] for k in ks]), look5=score([F[k] for k in ks]),
                              wb=score([W[k] for k in ks]), final_vs_wb=paired(N, W, ks),
                              final_vs_look5=paired(N, F, ks),
                              regimes={str(b): sum(int(N[k]["branch"]) == b for k in ks) for b in (0, 1, 2)})
    allN += [N[k] for k in ks]
    allF += [F[k] for k in ks]
    allW += [W[k] for k in ks]
    t = S["tuning"][bench]
    print(f"  {bench:8s} n={len(ks):3d} final {t['final']['f1']:.3f} (FA {t['final']['fa']:.3f}) | look 5 "
          f"{t['look5']['f1']:.3f} | WB-MMD {t['wb']['f1']:.3f} | regimes {t['regimes']}")
S["tuning"]["pooled"] = dict(final=score(allN), look5=score(allF), wb=score(allW))
# timer diagnosis of the final design on the held-out and development streams of the dependent regimes
dep_rows = [r for r in allN if r["bench"] in ("heldout", "dev2") and int(r["branch"]) > 0]
S["timer_narrow"] = dict(final=dict(score=score(dep_rows), first=first_share(dep_rows), own_timer=own_timer(dep_rows)))
t = S["timer_narrow"]["final"]
print(f"  dependent regimes of held-out and development streams: n={t['score']['n']} F1 {t['score']['f1']:.3f} | "
      f"first-test share {t['first']['share']:.2f} | own-period timer {t['own_timer']:.3f}")
for b in (0, 1, 2):
    idx = [i for i, r in enumerate(allN) if int(r["branch"]) == b]
    if idx:
        S["tuning"][f"regime{b}"] = dict(final=score([allN[i] for i in idx]), look5=score([allF[i] for i in idx]),
                                         wb=score([allW[i] for i in idx]))
        t = S["tuning"][f"regime{b}"]
        print(f"  regime {b}: n={len(idx)} final {t['final']['f1']:.3f} | look 5 {t['look5']['f1']:.3f} | "
              f"WB-MMD {t['wb']['f1']:.3f}")
print(f"  pooled: final {S['tuning']['pooled']['final']['f1']:.3f} | look 5 {S['tuning']['pooled']['look5']['f1']:.3f} "
      f"| WB-MMD {S['tuning']['pooled']['wb']['f1']:.3f}")

# wide-spacing development benchmark (resampled streams)
runs = {"final": {key(r): r for r in read("r6_devwide.jsonl")}, "look5": {}}
for r in read("r5_devwide.jsonl"):
    if r["params"].get("ld") == LOOK5["ld"] and r["params"].get("dep") == LOOK5["dep"] \
            and r["params"].get("r_used", 1.0) == LOOK5["r_used"]:
        runs["look5"][key(r)] = r
for r in read("ref.jsonl"):
    if r["bench"] == "devwide" and r["det"] in ("WB-MMD", "Clock"):
        runs.setdefault({"WB-MMD": "wb", "Clock": "clock"}[r["det"]], {})[key(r)] = r
ks = sorted(set.intersection(*[set(runs[k]) for k in ("final", "look5", "wb", "clock")]))
for k in ks:
    if int(runs["final"][k]["branch"]) != 2:
        ok = list(runs["final"][k]["alarms"]) == list(runs["look5"][k]["alarms"])
        same += ok
        diff += not ok
dep = [k for k in ks if int(runs["look5"][k]["branch"]) > 0]
print(f"== wide-spacing development benchmark: {len(ks)} realizations, {len(dep)} in the dependent regimes")
S["devwide"] = {}
for name in ("final", "look5", "wb", "clock"):
    R = runs[name]
    S["devwide"][name] = dict(all=score([R[k] for k in ks]), dep=score([R[k] for k in dep]),
                              first_dep=first_share([R[k] for k in dep]) if name != "clock" else None)
    d = S["devwide"][name]
    print(f"  {name:6s} F1 {d['all']['f1']:.3f} | dependent {d['dep']['f1']:.3f} | FA {d['all']['fa']:.3f}")
S["devwide"]["final_vs_wb"] = paired(runs["final"], runs["wb"], ks)

# AR(1) development streams
print("== AR(1) development streams, seeds 50-54, common target 20,000")
S["ardev"] = {}
ar = {"final": list(read("r6_ardev.jsonl")), "look5": list(read("r5_ardev.jsonl")),
      "wb": [r for r in read("ref.jsonl") if r["bench"] == "ardev" and r["det"] == "WB-MMD"]}
A5 = {key(r): r for r in ar["look5"]}
for r in ar["final"]:
    k = key(r)
    if k in A5 and int(r["branch"]) != 2:
        ok = list(r["alarms"]) == list(A5[k]["alarms"])
        same += ok
        diff += not ok
for name, rows in ar.items():
    out = {}
    for phi in sorted({r["psi"] for r in rows}):
        nul = [null_summary(r["alarms"], r["T"])["fa_per_1000"] for r in rows if r["psi"] == phi and r["kind"] == "null"]
        f1 = [ev(r)["f1"] for r in rows if r["psi"] == phi and r["kind"] != "null"]
        if nul and f1:
            out[f"{phi:g}"] = dict(fa=float(np.mean(nul)), f1=float(np.mean(f1)), n_null=len(nul))
    S["ardev"][name] = out
    print(f"  {name:6s} FA " + " ".join(f"{v['fa']:.3f}" for v in out.values()) + " | F1 "
          + " ".join(f"{v['f1']:.3f}" for v in out.values()))
S["identity_outside_regime2"] = dict(same=int(same), different=int(diff))
print(f"== realizations outside regime 2 with the alarms of the look-5 design: {same}; with other alarms: {diff}")

# ---- 4: wide-gap native-order development benchmark ----------------------------------------------
D = json.load(open(os.path.join(RES, "summary_devnatwide.json")))
dets = D["detectors"]
S["devnatwide"] = dict(n=D["n"], drifts=D["drifts"], detectors=dets,
                       better=sum(1 for d, v in dets.items() if v.get("p_holm") is not None and v["p_holm"] < 0.05
                                  and v["f1"] < dets["DECK"]["f1"]),
                       tested=sum(1 for v in dets.values() if v.get("p_holm") is not None))
print(f"== wide-gap native-order development benchmark: {D['n']} streams, {D['drifts']} drifts; DECK "
      f"{dets['DECK']['f1']:.3f}, look 5 {dets['DECK-v5']['f1']:.3f}, WB-MMD {dets['WB-MMD']['f1']:.3f}, Raw-MMD "
      f"{dets['Raw-MMD']['f1']:.3f}, Clock {dets['Clock']['f1']:.3f}; statistically better than "
      f"{S['devnatwide']['better']} of {S['devnatwide']['tested']}")

# ---- 5: number of configurations scored in the round ----------------------------------------------
cfgs = set()
for fn in sorted(os.listdir(OUT)):
    if fn.startswith("r6") and fn.endswith(".jsonl") and fn not in ("r6_new.jsonl", "r6_devwide.jsonl", "r6_ardev.jsonl"):
        for r in read(fn):
            p = dict(r["params"])
            p.pop("arl0", None)
            cfgs.add(json.dumps(p, sort_keys=True))
S["configurations_scored"] = len(cfgs)
print(f"== configurations scored in the round (development data alone): {len(cfgs)}")

json.dump(S, open(os.path.join(RES, "summary_deck_r6.json"), "w"), indent=1)
print("wrote results/summary_deck_r6.json")
