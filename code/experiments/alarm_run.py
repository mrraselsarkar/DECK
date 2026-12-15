"""Filtered runner for the var_alarm study: ardev null streams only (phi list, seeds) via devloop._job."""
import json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from experiments import devloop as D, bench as B

if __name__ == "__main__":
    tag, cfgfile, kinds, nseeds, workers = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5])
    cfgs = json.load(open(cfgfile))
    path = os.path.join(D.OUT, tag + ".jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if "error" not in r: done.add(D._key(r))
    jobs = []
    specs = [s for s in D._specs("ardev") if s["kind"] in kinds and s["seed"] < 50 + nseeds]
    for spec in specs:
        for p in cfgs:
            if (tag, B.cfg_id(p), "ardev", spec["stream"], spec["kind"], str(spec["psi"]), int(spec["seed"])) not in done:
                jobs.append((tag, "deck.var_alarm:DECKVar", "ardev", spec, p, tag))
    print(len(jobs), "jobs", flush=True)
    with open(path, "a") as f, Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(D._job, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 10 == 0: print(i, flush=True)
