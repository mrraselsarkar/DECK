"""Sixth design round, study 2 (development data alone): threshold rules that a detector can compute
online, on the effect sizes saved by r6_effect.py.

Rules (an alarm needs effect size > tau_t; after an alarm the next test is n + m later):
  abs    tau_t = delta for every stream
  quant  tau_t = kappa * q-quantile of the effect sizes seen so far (at least K0 of them)
  mad    tau_t = median + kappa * MAD of the effect sizes seen so far (at least K0 of them)
Reported per rule: the mean F1 on the real recorded-order streams, on the resampled streams, on the
AR(1) drift streams, and the alarms on the AR(1) null streams.  CPU bookkeeping on small arrays.

Usage (from code/): python experiments/r6_rules.py [--n 600 --m 300] [--feat resid --stat mmd]
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--m", type=int, default=300)
ap.add_argument("--feat", default="resid")
ap.add_argument("--stat", default="mmd")
ap.add_argument("--k0", type=int, default=8)
a = ap.parse_args()
L = pickle.load(open(os.path.join(RES, "devloop", f"r6_effect_{a.n}_{a.m}.pkl"), "rb"))[(a.feat, a.stat)]
N_, M_ = a.n, a.m


def alarms(x, rule, par):
    cs, v = x["cs"], x["v"]
    out, nxt = [], -1
    for i, (c, s) in enumerate(zip(cs, v)):
        if rule == "abs":
            tau = par[0]
        else:
            if i < a.k0:
                continue
            h = v[:i]
            if rule == "quant":
                tau = par[1] * np.quantile(h, par[0])
            else:
                med = np.median(h)
                tau = med + par[0] * 1.4826 * np.median(np.abs(h - med))
        if c < nxt:
            continue
        if s > tau:
            out.append(int(c + M_ - 1))
            nxt = c + M_ + N_
    return out


def groups(x):
    if x["bench"] == "ardev":
        return "ar_null" if x["kind"] == "null" else "ar_drift"
    return "real" if x["bench"] in ("devnat", "devnatwide") else "resampled"


def score(rule, par):
    g = {}
    for x in L:
        al = alarms(x, rule, par)
        k = groups(x)
        if k == "ar_null":
            g.setdefault(k, []).append(len(al))
        else:
            g.setdefault(k, []).append(evaluate(al, x["drifts"], x["T"], x["tol"])["f1"])
            if k == "real":
                g.setdefault("real_" + x["bench"], []).append(g[k][-1])
    return g


cands = [("abs", (d,)) for d in np.exp(np.linspace(np.log(1e-4), np.log(1.0), 40))]
cands += [("quant", (q, k)) for q in (0.5, 0.7, 0.8, 0.9, 0.95) for k in (1.0, 1.5, 2.0, 3.0, 5.0, 8.0)]
cands += [("mad", (k,)) for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30)]
rows = []
for rule, par in cands:
    g = score(rule, par)
    rows.append((rule, par, np.mean(g.get("real", [np.nan])), np.mean(g.get("real_devnatwide", [np.nan])),
                 np.mean(g.get("real_devnat", [np.nan])), np.mean(g.get("resampled", [np.nan])),
                 np.mean(g.get("ar_drift", [np.nan])), int(np.sum(g.get("ar_null", [0])))))
n_null = sum(groups(x) == "ar_null" for x in L)
print(f"{a.feat}/{a.stat}, windows ({N_}, {M_}); {sum(groups(x) == 'real' for x in L)} real, "
      f"{sum(groups(x) == 'resampled' for x in L)} resampled, {sum(groups(x) == 'ar_drift' for x in L)} AR drift, "
      f"{n_null} AR null streams")
print(f"{'rule':7s}{'parameters':>16s}{'real':>7s}{'wide':>7s}{'narrow':>7s}{'resamp':>7s}{'AR drift':>9s}{'AR null alarms':>15s}{'mean3':>7s}")
for rule in ("abs", "quant", "mad"):
    R = [r for r in rows if r[0] == rule]
    R.sort(key=lambda r: -np.nanmean([r[2], r[5], r[6]]))
    for r in R[:6]:
        print(f"{r[0]:7s}{str(tuple(round(float(x), 4) for x in r[1])):>16s}{r[2]:7.3f}{r[3]:7.3f}{r[4]:7.3f}{r[5]:7.3f}"
              f"{r[6]:9.3f}{r[7]:15d}{np.nanmean([r[2], r[5], r[6]]):7.3f}")
