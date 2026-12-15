"""Per-kind board of devloop records on devreal against DECK (ref.jsonl) and Raw-MMD.
Usage: python experiments/r7b_board.py TAG [TAG ...]    CPU only (reads records)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from deck.metrics import evaluate
OUT = os.path.join(os.path.dirname(HERE), "..", "results", "devloop")
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "results", "devloop"))


def load(path, det=None, bench="devreal"):
    rows = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("bench") != bench or "error" in r or (det and r.get("det") != det):
            continue
        m = evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])
        rows[(r["stream"], r["kind"], r["seed"], str(r.get("psi")))] = (m, len(r["alarms"]), len(r["drifts"]))
    return rows


def board(name, rows):
    ks = ["abrupt", "gradual", "incabr", "increc"]
    f = [v[0]["f1"] for v in rows.values()]
    s = f"{name:14s} n={len(rows):2d} F1 {np.mean(f):.3f} alarms {sum(v[1] for v in rows.values()):4d} |"
    for k in ks:
        s += f" {k} {np.mean([v[0]['f1'] for q, v in rows.items() if q[1] == k]):.3f}"
    return s


if __name__ == "__main__":
    ref = os.path.join(OUT, "ref.jsonl")
    base = load(ref, "DECK")
    print(board("DECK", base))
    print(board("Raw-MMD", load(ref, "Raw-MMD")))
    for tag in sys.argv[1:]:
        r = load(os.path.join(OUT, tag + ".jsonl"))
        print(board(tag, r))
        j = [q for q in r if q in base]
        d = np.array([r[q][0]["f1"] - base[q][0]["f1"] for q in j])
        print(f"   vs DECK paired: win {(d > 1e-9).sum()} tie {(abs(d) <= 1e-9).sum()} loss {(d < -1e-9).sum()} mean diff {d.mean():+.3f}")
