"""Run an r7d configuration on the development sets, only on the streams where it can differ from the current DECK.

Why this is exact.  The detector acts only in regime 0 and only at an event (r consecutive rejections of the
unchanged test) that comes within act_L samples of a restart; before such an event the code path, the random
numbers of the tests and the restarts are those of the current DECK (the screen consumes no random numbers).
A stream whose current-DECK alarm sequence has no period of at most act_L samples (the first period counts from
the end of the burn-in, 1,200) therefore has identical alarms, and the stored record of r7_base is copied into
the full record of the tag.  Regimes 1 and 2 are untouched by the new code (identical by construction).
usage: r7d_run.py NAME CFGFILE BENCH[,BENCH..] WORKERS     -> results/devloop/r7d_<NAME>.jsonl (all streams)
GPU: all kernel work (CUDA required); CPU: bookkeeping."""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
from experiments import devloop as L, bench as B
name, cfgf, benches, workers = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4])
def main():

    params = json.load(open(cfgf))[0]; act = params["v0"]["act_L"]; tag = f"r7d_f_{name}"
    reg = json.load(open(os.path.join(L.OUT, "regimes3.json")))
    base = {}
    for l in open(os.path.join(L.OUT, "r7_base.jsonl")):
        r = json.loads(l)
        if "error" not in r: base[(r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))] = r
    path = os.path.join(L.OUT, f"{tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if "error" not in r: done.add((r["bench"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"])))
    jobs, copies = [], []
    for b in benches:
        for sp in B.stream_specs(b):
            k = (b, sp["stream"], sp["kind"], str(sp["psi"]), int(sp["seed"]))
            if k in done or k not in base: continue
            r0 = base[k]; prev = 1200; cand = False
            for a in r0["alarms"]:
                cand |= (a - prev) <= act; prev = a + 1
            if reg.get(f"{b}|{sp['stream']}|{sp['kind']}|{sp['psi']}|{sp['seed']}") == 0 and cand:
                jobs.append((tag, "deck.var_r7d:DECK7d", b, sp, params, tag))
            else:
                c = dict(r0); c.update(tag=tag, factory="deck.var_r7d:DECK7d", det=tag, cfg=B.cfg_id(params), params=params, copied=True)
                copies.append(c)
    print(f"{tag}: {len(jobs)} runs, {len(copies)} copied", flush=True)
    with open(path, "a") as f:
        for c in copies: f.write(json.dumps(c) + "\n")
        t0 = time.time()
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(L._job, jobs), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                if "error" in r: print("ERROR", r["stream"], r["error"], flush=True)
                if i % 5 == 0: print(f"  {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)

if __name__ == '__main__':
    main()
