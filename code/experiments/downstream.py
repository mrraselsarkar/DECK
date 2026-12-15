"""Downstream accuracy of an online classifier that is reset at detector alarms
(reviewer comment 15).

For every labelled stream realisation of a benchmark run (tuned mode), the
prequential (test-then-train) accuracy of an online Gaussian naive Bayes
learner is computed under four kinds of reset policy:

* none    : the learner is never reset;
* oracle  : the learner is reset at every true drift point;
* <det>   : the learner is reset at the alarms that detector <det> raised
            in the benchmark run (raw alarm indices stored in the jsonl);
* periodic: reset every 5,000 samples (a label-free reset that ignores data).

Accuracy is measured from sample 300 on.  Output: results/downstream_<bench>.csv
Usage: python experiments/downstream.py usp [workers]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck.learner import prequential  # noqa: E402
from experiments.bench import load_stream, RES, RAW  # noqa: E402

START = 300


def one(args):
    bench, spec, policies = args
    X, y, drifts = load_stream(bench, spec)
    out = []
    for name, resets in policies.items():
        if resets == "oracle":
            r = list(drifts)
        elif resets == "periodic":
            r = list(range(5000, len(y), 5000))
        elif resets == "none":
            r = []
        else:
            r = resets
        correct, _ = prequential(X, y, reset_at=r)
        out.append(dict(stream=spec["stream"], kind=spec["kind"], psi=spec["psi"], seed=spec["seed"],
                        policy=name, acc=float(correct[START:].mean()), n_resets=len(r)))
    return out


def main():
    bench = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    alarms = {}
    for line in open(os.path.join(RAW, f"{bench}__tuned.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if "error" in r or r.get("skipped") or r["det"].endswith("-cpu"):
            continue                       # archived CPU records are not reported
        key = (r["stream"], r["kind"], json.dumps(r["psi"]), r["seed"])
        alarms.setdefault(key, {})[r["det"]] = r["alarms"]
    jobs = []
    for (stream, kind, psi, seed), d in alarms.items():
        spec = dict(stream=stream, kind=kind, psi=json.loads(psi), seed=seed)
        pol = {"none": "none", "oracle": "oracle", "periodic": "periodic"}
        pol.update(d)
        jobs.append((bench, spec, pol))
    with Pool(workers) as p:
        rows = [x for res in p.imap_unordered(one, jobs) for x in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"downstream_{bench}.csv"), index=False)
    s = df.groupby("policy").acc.agg(["mean", "std", "size"]).sort_values("mean", ascending=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
