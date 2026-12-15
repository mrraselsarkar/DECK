"""Development-data evidence behind the final DECK design (fifth test look), in one summary file.

1. Timer diagnosis of the look-4 design on the narrow-spacing tuning sets (held-out and development
   streams): share of alarms raised at the first test after a restart in the dependent regimes, and
   the F1 of a data-blind timer with the detector's own period n + m.  The same for the tuned WB-MMD.
2. The final design, the look-4 design, WB-MMD and the Clock on the wide-spacing development
   benchmark (bench "devwide": gaps between changes uniform on 2,000-12,000).
3. The final design on the 94 tuning realizations (held-out, development, native-order development),
   per set and per regime, against the look-4 design and WB-MMD.
4. The final design on the AR(1) development streams at the common target 20,000.

No test stream is read.  Output: results/summary_deck_final.json and a printed report.
CPU bookkeeping on small index arrays (alarm and change indices); the detector runs that produced the
records were on the GPU.

Usage (from code/): python experiments/deck_final.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate, null_summary  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
WB = {"arl0": 20000.0, "l": "auto", "m0": 400, "n0": 1000}
BURN = 1200


def read(fn, bench=None, det=None):
    out = []
    for line in open(os.path.join(RES, fn), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or (bench and r.get("bench") != bench) or (det and r.get("det") != det):
            continue
        out.append(r)
    return out


def key(r):
    return (r["stream"], r["kind"], json.dumps(r["psi"]), int(r["seed"]))


def prm(r):
    return r["params"] if isinstance(r["params"], dict) else json.loads(r["params"])


def ev(r):
    return evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])


def first_share(rows):
    """Pooled share of alarm-to-alarm intervals that end at the first test after the restart."""
    num = den = 0
    for r in rows:
        a = np.sort(np.asarray(r["alarms"], dtype=np.int64))
        if a.size > 1 and r.get("n") and r.get("m"):
            k = np.round((np.diff(a) - r["n"]) / r["m"])
            num += int(np.sum(k <= 1))
            den += int(k.size)
    return dict(first=num, intervals=den, share=num / den if den else float("nan"))


def own_timer(rows):
    """Mean F1 of a data-blind timer whose period is the detector's restart cycle n + m."""
    f = []
    for r in rows:
        P = int(r["n"] + r["m"])
        f.append(evaluate(np.arange(BURN + P - 1, r["T"], P), r["drifts"], r["T"], r["tol"])["f1"])
    return float(np.mean(f))


def score(rows):
    e = [ev(r) for r in rows]
    return dict(n=len(rows), f1=float(np.mean([x["f1"] for x in e])),
                precision=float(np.mean([x["precision"] for x in e])), recall=float(np.mean([x["recall"] for x in e])),
                fa=float(np.mean([x["fa_per_1000"] for x in e])),
                delay=float(np.nanmedian([x["median_delay"] for x in e])))


def paired(A, B, ks):
    a = np.array([ev(A[k])["f1"] for k in ks])
    b = np.array([ev(B[k])["f1"] for k in ks])
    d = a - b
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="zsplit").pvalue)
    return dict(win=int(np.sum(d > 1e-9)), tie=int(np.sum(np.abs(d) <= 1e-9)), loss=int(np.sum(d < -1e-9)), p=p)


S = {}

# ---- 1 and 3: the tuning sets -------------------------------------------------------------------
sets = {}
for bench, wbfile in (("heldout", "raw/heldout__grid.jsonl"), ("dev2", "raw/dev2__top.jsonl"),
                      ("devnat", "devloop/ref.jsonl")):
    N = {key(r): r for r in read("devloop/r5_new.jsonl", bench)}
    F = {key(r): r for r in read("devloop/r3_frozen.jsonl", bench)}
    W = {key(r): r for r in read(wbfile, bench, "WB-MMD") if all(prm(r).get(k) == v for k, v in WB.items())}
    ks = sorted(set(N) & set(F) & set(W))
    sets[bench] = (N, F, W, ks)
print("== tuning sets (narrow spacing of the changes)")
S["tuning"] = {}
allN, allF, allW = [], [], []
for bench, (N, F, W, ks) in sets.items():
    S["tuning"][bench] = dict(final=score([N[k] for k in ks]), look4=score([F[k] for k in ks]),
                              wb=score([W[k] for k in ks]), final_vs_wb=paired(N, W, ks),
                              regimes={str(b): sum(int(N[k]["branch"]) == b for k in ks) for b in (0, 1, 2)})
    allN += [N[k] for k in ks]
    allF += [F[k] for k in ks]
    allW += [W[k] for k in ks]
    t = S["tuning"][bench]
    print(f"  {bench:8s} n={len(ks):3d} final {t['final']['f1']:.3f} (FA {t['final']['fa']:.3f}) | look 4 "
          f"{t['look4']['f1']:.3f} | WB-MMD {t['wb']['f1']:.3f} | regimes {t['regimes']}")
S["tuning"]["pooled"] = dict(final=score(allN), look4=score(allF), wb=score(allW))
for b in (0, 1, 2):
    idx = [i for i, r in enumerate(allN) if int(r["branch"]) == b]
    if idx:
        S["tuning"][f"regime{b}"] = dict(final=score([allN[i] for i in idx]), look4=score([allF[i] for i in idx]),
                                         wb=score([allW[i] for i in idx]))
        t = S["tuning"][f"regime{b}"]
        print(f"  regime {b}: n={len(idx)} final {t['final']['f1']:.3f} | look 4 {t['look4']['f1']:.3f} | WB-MMD {t['wb']['f1']:.3f}")
print(f"  pooled: final {S['tuning']['pooled']['final']['f1']:.3f} | look 4 {S['tuning']['pooled']['look4']['f1']:.3f} "
      f"| WB-MMD {S['tuning']['pooled']['wb']['f1']:.3f}")

# timer diagnosis on the resampled tuning sets (held-out and development), dependent regimes of look 4
print("== timer diagnosis, held-out and development streams, dependent regimes of the look-4 design")
D = {}
for name, pick in (("look4", 1), ("final", 0), ("wb", 2)):
    rows = []
    for bench in ("heldout", "dev2"):
        N, F, W, ks = sets[bench]
        src = (N, F, W)[pick]
        rows += [src[k] for k in ks if int(F[k]["branch"]) > 0]
    D[name] = dict(score=score(rows), first=first_share(rows), own_timer=own_timer(rows),
                   level=float(np.median([r.get("alpha", np.nan) for r in rows])),
                   n=float(np.median([r["n"] for r in rows])), m=float(np.median([r["m"] for r in rows])))
    d = D[name]
    print(f"  {name:6s} n={d['score']['n']} F1 {d['score']['f1']:.3f} | first-test share {d['first']['first']}/"
          f"{d['first']['intervals']} = {d['first']['share']:.2f} | own-period timer {d['own_timer']:.3f} | "
          f"level {d['level']:.3f}, windows {d['n']:.0f}+{d['m']:.0f}")
# the tuned data-blind Clock (period 2,000) on the same realizations
rows = []
for bench, fn in (("heldout", "raw/heldout__grid.jsonl"), ("dev2", "raw/dev2__top.jsonl")):
    N, F, W, ks = sets[bench]
    C = {key(r): r for r in read(fn, bench, "Clock") if prm(r).get("period") == 2000}
    rows += [C[k] for k in ks if int(F[k]["branch"]) > 0 and k in C]
D["clock"] = dict(score=score(rows))
print(f"  clock  n={len(rows)} F1 {D['clock']['score']['f1']:.3f}")
S["timer_narrow"] = D

# ---- 2: wide-spacing development benchmark -----------------------------------------------------
runs = {}
for r in read("devloop/r5_devwide.jsonl", "devwide"):
    p = r["params"]
    lab = "look4" if (p.get("dep", {}).get("arl0") == 2000.0 and p.get("r_used", 1.0) == 1.0) else \
        f"u{p.get('r_used', 1.0):g}_A{p['dep']['arl0']:g}"
    runs.setdefault(lab, {})[key(r)] = r
for r in read("devloop/ref.jsonl", "devwide"):
    runs.setdefault({"WB-MMD": "wb", "Clock": "clock"}.get(r["det"], r["det"]), {})[key(r)] = r
runs["final"] = runs.pop("u3_A20000")
ks = sorted(set.intersection(*[set(runs[k]) for k in ("final", "look4", "wb", "clock")]))
dep = [k for k in ks if int(runs["look4"][k]["branch"]) > 0]
ind = [k for k in ks if int(runs["look4"][k]["branch"]) == 0]
print(f"== wide-spacing development benchmark: {len(ks)} realizations, {len(dep)} in the dependent regimes")
S["devwide"] = {}
for name in ("final", "look4", "wb", "clock"):
    R = runs[name]
    S["devwide"][name] = dict(all=score([R[k] for k in ks]), dep=score([R[k] for k in dep]),
                              ind=score([R[k] for k in ind]),
                              first_dep=first_share([R[k] for k in dep]) if name != "clock" else None,
                              own_timer_dep=own_timer([R[k] for k in dep]) if name != "clock" else None)
    d = S["devwide"][name]
    print(f"  {name:6s} F1 {d['all']['f1']:.3f} | regime 0 {d['ind']['f1']:.3f} | dependent {d['dep']['f1']:.3f} | "
          f"FA {d['all']['fa']:.3f} | delay {d['all']['delay']:.0f}"
          + (f" | first-test share {d['first_dep']['share']:.2f} | own-period timer {d['own_timer_dep']:.3f}"
             if d["first_dep"] else ""))
S["devwide"]["final_vs_wb"] = paired(runs["final"], runs["wb"], ks)
S["devwide"]["final_vs_look4"] = paired(runs["final"], runs["look4"], ks)
print("  final against WB-MMD:", S["devwide"]["final_vs_wb"], "| against look 4:", S["devwide"]["final_vs_look4"])

# ---- 4: AR(1) development streams ---------------------------------------------------------------
print("== AR(1) development streams, seeds 50-54, common target 20,000")
S["ardev"] = {}
for name, rows in (("final", read("devloop/r5_ardev.jsonl", "ardev")), ("look4", read("devloop/ref.jsonl", "ardev", "DECK")),
                   ("wb", read("devloop/ref.jsonl", "ardev", "WB-MMD"))):
    out = {}
    for phi in sorted({r["psi"] for r in rows}):
        nul = [null_summary(r["alarms"], r["T"])["fa_per_1000"] for r in rows if r["psi"] == phi and r["kind"] == "null"]
        f1 = [ev(r)["f1"] for r in rows if r["psi"] == phi and r["kind"] != "null"]
        if nul and f1:
            out[f"{phi:g}"] = dict(fa=float(np.mean(nul)), f1=float(np.mean(f1)), n_null=len(nul))
    S["ardev"][name] = out
    print(f"  {name:6s} FA " + " ".join(f"{v['fa']:.3f}" for v in out.values()) + " | F1 "
          + " ".join(f"{v['f1']:.3f}" for v in out.values()))

json.dump(S, open(os.path.join(RES, "summary_deck_final.json"), "w"), indent=1)
print("wrote results/summary_deck_final.json")
