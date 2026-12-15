#!/usr/bin/env bash
# Development check of branch-specific configurations: the held-out optimum of DECK within each
# dependence branch, run on the development streams.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
r() { "$PY" experiments/dev.py run --bench dev --label "$1" --det DECK --params "$2" --workers $W; }
r "iidbest" '{"arl0": 20000.0, "m0": 600, "n0": 1200, "ref_cur_ratio": 1}'
r "depbest" '{"arl0": 2000.0, "m0": 400, "n0": 1000, "ref_cur_ratio": 1}'
r "iid2" '{"arl0": 20000.0, "m0": 400, "n0": 800, "ref_cur_ratio": 1}'
r "dep2" '{"arl0": 2000.0, "m0": 240, "n0": 1200}'
echo branch done
