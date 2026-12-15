"""Development loop for DECK design candidates.  No test benchmark is read here.

A candidate is a class ``module:Class`` (or a detector name known to bench.build) whose instances are
built as ``Cls(**params)`` and expose ``run(X, y=None, seed=0) -> alarm indices``.  It runs on the
development sets

  heldout  32 semi-synthetic realizations of UWave and Yoga (tol 1,500)
  dev2     48 semi-synthetic realizations of six further USP DS streams (tol 1,500)
  devnat   14 native-order realizations of seven further streams with injected drifts (tol 2,000)
  ardev    AR(1) development streams, seeds 50-54: null (false alarms) and mean/cov drifts (F1)

and is scored against the tuned baselines and DECK v2 on the same realizations.

Usage (from code/):
  python experiments/devloop.py run --tag NAME --factory deck.var_x:Cls --configs '[{...}, ...]'
         [--sets heldout,dev2,devnat] [--workers 2]
  python experiments/devloop.py show --tag NAME [--sets heldout,dev2,devnat]
  python experiments/devloop.py refrun --dets DECK,WB-MMD,... [--sets devnat,ardev] [--workers 2]
  python experiments/devloop.py ref [--sets heldout,dev2,devnat]
  python experiments/devloop.py top [--dets ...] [--workers 2]   # stage-2 configs of all baselines on devnat

Records: results/devloop/<tag>.jsonl (resumable: finished (config, realization) pairs are skipped).
Reference records of the tuned detectors: heldout -> results/raw/heldout__grid.jsonl,
dev2 -> results/raw/dev2__top.jsonl, devnat and ardev -> results/devloop/ref.jsonl (refrun).
CPU parts: stream loading and bookkeeping; the detectors run on the GPU as in bench.py.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
from experiments import bench as B  # noqa: E402
from deck.metrics import evaluate, null_summary  # noqa: E402

OUT = os.path.join(B.RES, "devloop")
os.makedirs(OUT, exist_ok=True)
SETS = ["heldout", "dev2", "devnat"]
# the 14 baselines of the main comparison and the data-blind reference
MAIN14 = ["WB-MMD", "Raw-MMD", "KSWIN", "QuantTree", "EI-kMeans", "Scan-B", "QT-EWMA", "DriftLens", "CTM",
          "NEWMA", "FoMED-TKDE", "HDDM-W", "ADWIN", "HDDM-A"]
REF_FILES = {"heldout": ("heldout", "grid"), "dev2": ("dev2", "top")}


def _specs(bench):
    return B.stream_specs(bench)


def _build(factory, params):
    if ":" in factory:
        mod, cls = factory.split(":")
        return getattr(importlib.import_module(mod), cls)(**params)
    return B.build(factory, params)


def _job(args):
    tag, factory, bench, spec, params, det = args
    out = dict(tag=tag, factory=factory, det=det, bench=bench, cfg=B.cfg_id(params), params=params, **spec)
    try:
        X, y, drifts = B.load_stream(bench, spec)
        d = _build(factory, params)
        if getattr(d, "supervised", False) and y is None:
            out["skipped"] = "no labels"
            return out
        t0 = time.perf_counter()
        sup = getattr(d, "supervised", False) or det == "DriftLens"
        alarms = d.run(X, y if sup else None, seed=int(spec["seed"]))
        out["runtime"] = time.perf_counter() - t0
        out["T"] = int(len(X))
        out["drifts"] = [int(v) for v in drifts]
        out["tol"] = B.TOL[bench]
        out["alarms"] = [int(a) for a in np.asarray(alarms)]
        for attr in ("b_", "gap_", "n_", "m_", "alpha_", "r_", "branch_", "branch2_", "pfilt_"):
            if hasattr(d, attr):
                v = getattr(d, attr)
                try:
                    out[attr.rstrip("_")] = float(v) if v is not None else None
                except (TypeError, ValueError):
                    out[attr.rstrip("_")] = str(v)
        if getattr(d, "uses_gpu", False):
            try:
                from deck.gpu import run_info
                out.update(run_info())
            except Exception:
                pass
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-2000:]
    return out


def _key(r):
    return (r.get("det"), r["cfg"], r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def _regime_ok(bench, spec, regimes):
    if not regimes:
        return True
    reg = json.load(open(os.path.join(OUT, "regimes3.json")))
    return reg.get(f"{bench}|{spec['stream']}|{spec['kind']}|{spec['psi']}|{spec['seed']}") in regimes


def run(tag, factory, configs, sets, workers, det=None, regimes=None):
    path = os.path.join(OUT, f"{tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add(_key(r))
    det = det or tag
    jobs = []
    for bench in sets:
        for spec in _specs(bench):
            if not _regime_ok(bench, spec, regimes):
                continue
            for p in configs:
                k = (det, B.cfg_id(p), bench, spec["stream"], spec["kind"], str(spec["psi"]), int(spec["seed"]))
                if k not in done:
                    jobs.append((tag, factory, bench, spec, p, det))
    print(f"{tag}: {len(jobs)} jobs ({len(configs)} configs x {sets})", flush=True)
    t0 = time.time()
    n_err = 0
    with open(path, "a", encoding="utf-8") as f, Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                n_err += 1
                if n_err <= 3:
                    print("ERROR", r["stream"], r["error"], r.get("trace", "")[-600:], flush=True)
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"{tag}: done in {time.time() - t0:.0f}s, errors {n_err}", flush=True)


def _rows(path, filt=None):
    rows, seen = [], set()
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or r.get("skipped"):
            continue
        if filt and not filt(r):
            continue
        bench = r.get("bench")
        k = (r.get("det"), r["cfg"], bench, r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))
        if k in seen:
            continue
        seen.add(k)
        m = evaluate(r["alarms"], r["drifts"], r["T"], r["tol"]) if r["drifts"] else null_summary(r["alarms"], r["T"])
        rows.append(dict(det=r.get("det"), cfg=r["cfg"], bench=bench, stream=r["stream"], kind=r["kind"],
                         psi=r["psi"], seed=int(r["seed"]), params=json.dumps(r["params"], sort_keys=True),
                         branch=r.get("branch"), **m))
    return rows


def reference(sets):
    """F1 of the tuned configuration of every main baseline, Clock and DECK v2 on the dev sets."""
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    dets = ["DECK"] + MAIN14 + ["Clock"]
    want = {d: B.cfg_id(B.tuned_params(d, tuned)) for d in dets}
    rows = []
    for s in sets:
        path = os.path.join(OUT, "ref.jsonl")
        for r in _rows(path, lambda r: r.get("bench") == s and r["det"] in want and r["cfg"] == want[r["det"]]):
            rows.append(r)
        if s in REF_FILES:
            b, mode = REF_FILES[s]
            path = os.path.join(B.RAW, f"{b}__{mode}.jsonl")
            for r in _rows(path, lambda r: r["det"] in want and r["cfg"] == want[r["det"]]):
                r["bench"] = s
                rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["psi"] = df["psi"].astype(str)
        df = df.drop_duplicates(subset=["det", "bench", "stream", "kind", "psi", "seed"])
    return df


def refrun(dets, sets, workers):
    tuned = json.load(open(os.path.join(B.RES, "tuned.json")))
    for d in dets:
        p = B.tuned_params(d, tuned)
        sets_d = [s for s in sets if s != "ardev"]
        if sets_d:
            run("ref", d, [p], sets_d, workers, det=d)
        if "ardev" in sets and d in B.ARL_DETS + ["DECK"]:
            run("ref", d, [B.common_target_params(d, tuned)], ["ardev"], workers, det=d)


def top(dets, workers):
    """Stage-2 configurations of every detector (results/stage2_configs.json) on devnat, for the
    third tuning stage of all detectors alike (tag devnat_top)."""
    cfgs = json.load(open(os.path.join(B.RES, "stage2_configs.json")))
    for det, cl in cfgs.items():
        if det.startswith("_") or det.startswith("DECK") or (dets and det not in dets):
            continue
        run("devnat_top", det, cl, ["devnat"], workers, det=det)


def _key_cols():
    return ["stream", "kind", "psi", "seed"]


def show(tag, sets, top=8):
    path = os.path.join(OUT, f"{tag}.jsonl")
    cand = pd.DataFrame(_rows(path, lambda r: r.get("bench") in sets))
    ref = reference([s for s in sets if s != "ardev"])
    if cand.empty:
        print("no records")
        return
    cand["psi"] = cand["psi"].astype(str)
    if not ref.empty:
        ref["psi"] = ref["psi"].astype(str)
    for s in sets:
        c = cand[cand.bench == s]
        if c.empty:
            continue
        print(f"\n== {s}")
        if s == "ardev":
            nul = c[c.kind == "null"].groupby(["params", "psi"])["fa_per_1000"].mean().unstack()
            drift = c[c.kind != "null"].groupby("params")["f1"].mean()
            print("null FA/1k by phi (target A=20k allows 0.05):")
            print(nul.round(3).to_string())
            print("F1 on mean/cov drifts:")
            print(drift.round(3).to_string())
            continue
        n_real = len(_specs(s))
        g = c.groupby("params").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"),
                                     delay=("median_delay", "median"), n=("f1", "size"))
        g = g[g.n == n_real].sort_values("f1", ascending=False)
        r = ref[ref.bench == s] if not ref.empty else ref
        rb = (r.groupby("det").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
              .sort_values("f1", ascending=False)) if not r.empty else None
        if rb is not None:
            print("reference (tuned):", ", ".join(f"{d} {v.f1:.3f}" for d, v in rb.head(6).iterrows()),
                  f"| n={int(rb.n.max())}")
            best_base = rb.drop(index="DECK", errors="ignore").f1.idxmax()
        for params, v in g.head(top).iterrows():
            line = f"  F1 {v.f1:.3f}  FA/1k {v.fa:.3f}  delay {v.delay:6.0f}  {params}"
            if rb is not None:
                cc = c[c.params == params].set_index(_key_cols())["f1"]
                for d in ("DECK", best_base):
                    rr = r[r.det == d].set_index(_key_cols())["f1"]
                    j = cc.index.intersection(rr.index)
                    if len(j):
                        dd = cc.loc[j] - rr.loc[j]
                        line += f" | vs {d}: {int((dd > 1e-9).sum())}/{int((dd.abs() <= 1e-9).sum())}/{int((dd < -1e-9).sum())}"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show", "ref", "refrun", "top"])
    ap.add_argument("--tag")
    ap.add_argument("--factory")
    ap.add_argument("--configs", default="[{}]")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dets", default="")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--regime", default="", help="comma list of DECK3 burn-in regimes to run (regimes3.json)")
    a = ap.parse_args()
    sets = a.sets.split(",")
    if a.cmd == "run":
        cfgs = json.loads(open(a.configs[1:]).read()) if a.configs.startswith("@") else json.loads(a.configs)
        run(a.tag, a.factory, cfgs, sets, a.workers,
            regimes=[int(x) for x in a.regime.split(",") if x != ""] or None)
    elif a.cmd == "show":
        show(a.tag, sets, a.top)
    elif a.cmd == "top":
        top([d for d in a.dets.split(",") if d], a.workers)
    elif a.cmd == "refrun":
        refrun(a.dets.split(","), sets, a.workers)
    else:
        ref = reference(sets)
        for s in sets:
            r = ref[ref.bench == s]
            if r.empty:
                continue
            t = r.groupby("det").agg(f1=("f1", "mean"), fa=("fa_per_1000", "mean"), n=("f1", "size"))
            print(f"\n== {s}\n" + t.sort_values("f1", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
