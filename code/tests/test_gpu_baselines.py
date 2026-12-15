"""GPU equivalence of seven baselines against the stored CPU results.

Detectors: WB-MMD, CTM, FoMED-TKDE (deck/baselines_kernel.py), Scan-B, NEWMA
(deck/baselines_online.py), KSWIN, DriftLens (deck/baselines_classic.py).

For every detector the test picks stored records of ``results/raw/heldout__grid.jsonl``
(the tuned configuration of ``results/tuned.json``; both psi = 0.0 and psi = 0.9 streams),
reruns them on the GPU through ``experiments.bench.job(("heldout", spec, det, params))``
and requires the alarms to be identical to the stored CPU alarms.  For the first record
of every detector the same job is also run with ``DECK_DEVICE=cpu`` in a subprocess
(NumPy path) to time CPU against GPU on the same machine state.

Usage (from the code folder; KSWIN and DriftLens need the ``river`` package):
    python tests/test_gpu_baselines.py                    # all seven, 4 records each
    python tests/test_gpu_baselines.py --dets NEWMA,CTM --n 6
    python tests/test_gpu_baselines.py --no-timing
pytest runs ``test_gpu_baselines_quick`` (two records per detector, no timing).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

RAW = os.path.join(CODE, "..", "results", "raw", "heldout__grid.jsonl")
TUNED = os.path.join(CODE, "..", "results", "tuned.json")
DETS = ["WB-MMD", "CTM", "FoMED-TKDE", "Scan-B", "NEWMA", "KSWIN", "DriftLens"]
NEEDS_RIVER = {"KSWIN", "DriftLens"}


def load_records(dets):
    tuned = json.load(open(TUNED))
    out = {d: [] for d in dets}
    for line in open(RAW):
        r = json.loads(line)
        det = r["det"][:-4] if r["det"].endswith("-cpu") else r["det"]   # CPU records archived as "<det>-cpu"
        if det in out and r.get("device", "cpu") == "cpu" and "alarms" in r and "error" not in r:
            out[det].append(r)
    return tuned, out


def pick(records, tuned_params, n):
    """n records of the tuned configuration, balanced over psi = 0.0 / 0.9, cheapest first
    (stored runtime), then one record of a non-tuned configuration if n >= 4."""
    tun = [r for r in records if r["params"] == tuned_params]
    chosen = []
    for psi in (0.0, 0.9):
        pool = sorted((r for r in tun if abs(float(r["psi"]) - psi) < 1e-9), key=lambda r: r["runtime"])
        # different (stream, kind) first
        seen, k = set(), 0
        for r in pool:
            key = (r["stream"], r["kind"])
            if key not in seen and k < max(1, n // 2):
                chosen.append(r)
                seen.add(key)
                k += 1
    # fill up with other tuned records, then with other configurations of both psi
    others = [r for r in tun if r not in chosen]
    others += [r for r in sorted(records, key=lambda r: r["runtime"]) if r["params"] != tuned_params]
    for r in others:
        if len(chosen) >= n:
            break
        chosen.append(r)
    return chosen[:n]


def spec_of(r):
    return dict(stream=r["stream"], kind=r["kind"], psi=r["psi"], seed=r["seed"])


def run_job(det, params, spec):
    from experiments.bench import job
    return job(("heldout", spec, det, params))


def child():
    """Subprocess entry: run one record with DECK_DEVICE=cpu and print its job() output."""
    a = json.loads(sys.argv[2])
    out = run_job(a["det"], a["params"], a["spec"])
    print("RESULT" + json.dumps({k: out.get(k) for k in ("alarms", "runtime", "device", "error")}))


def check(dets, n, timing):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (gpu-compute rule); check the driver and the torch build")
    try:
        import river  # noqa: F401
        have_river = True
    except Exception:
        have_river = False
    tuned, recs = load_records(dets)
    # CUDA context and the cuBLAS / cuSOLVER handles before any timing
    w = torch.randn(64, 64, dtype=torch.float64, device="cuda")
    (w @ w).sum().item()
    torch.linalg.svd(w)
    torch.linalg.eigvalsh(w @ w.T)
    torch.cuda.synchronize()
    ok_all, rows = True, []
    for det in dets:
        if det in NEEDS_RIVER and not have_river:
            print(f"{det}: SKIPPED, the river package is not installed in this interpreter")
            ok_all = False
            continue
        sel = pick(recs[det], tuned[det], n)
        for i, r in enumerate(sel):
            spec = spec_of(r)
            t0 = time.perf_counter()
            out = run_job(det, r["params"], spec)
            wall = time.perf_counter() - t0
            if "error" in out:
                print(f"{det}: ERROR {out['error']}\n{out.get('trace', '')}")
                ok_all = False
                continue
            same = list(out["alarms"]) == list(r["alarms"])
            ok_all &= same
            tun = "tuned" if r["params"] == tuned[det] else "other"
            row = dict(det=det, stream=r["stream"], kind=r["kind"], psi=r["psi"], seed=r["seed"], cfg=tun,
                       n_alarms=len(r["alarms"]), same=same, gpu_s=out["runtime"], stored_cpu_s=r["runtime"],
                       device=out.get("device"))
            if not same:
                a, b = list(r["alarms"]), list(out["alarms"])
                row["cpu_alarms"], row["gpu_alarms"] = a, b
            if timing and i == 0:
                env = dict(os.environ, DECK_DEVICE="cpu")
                arg = json.dumps(dict(det=det, params=r["params"], spec=spec))
                p = subprocess.run([sys.executable, __file__, "--child", arg], env=env, capture_output=True, text=True)
                line = [x for x in p.stdout.splitlines() if x.startswith("RESULT")]
                if line:
                    c = json.loads(line[-1][6:])
                    row["cpu_rerun_s"] = c["runtime"]
                    row["cpu_rerun_same_as_stored"] = (c["alarms"] == list(r["alarms"]))
                else:
                    row["cpu_rerun_error"] = p.stderr[-400:]
            rows.append(row)
            print(json.dumps(row), flush=True)
    print("\nSUMMARY")
    for det in dets:
        rr = [x for x in rows if x["det"] == det]
        if not rr:
            continue
        t = [x for x in rr if "cpu_rerun_s" in x]
        tt = f"  record 1: CPU {t[0]['cpu_rerun_s']:.1f}s vs GPU {t[0]['gpu_s']:.1f}s" if t else ""
        print(f"{det:11s} records {len(rr)}  identical {sum(x['same'] for x in rr)}/{len(rr)}{tt}")
    print("ALL IDENTICAL" if ok_all else "DIFFERENCES FOUND OR RECORDS SKIPPED")
    return ok_all


def test_gpu_baselines_quick():
    assert check(DETS, 2, False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child()
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default=",".join(DETS))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--no-timing", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if check(a.dets.split(","), a.n, not a.no_timing) else 1)
