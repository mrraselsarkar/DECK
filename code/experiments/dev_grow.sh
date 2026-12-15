#!/usr/bin/env bash
# Development check of the growing reference with the single rule on the streams without
# dependence (psi = 0), the branch where the strict operating points did best.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
r() { "$PY" experiments/dev.py run --bench dev --psi 0.0 --label "$1" --det DECK --params "$2" --workers $W; }
r g1r1_A20000  '{"arl0": 20000.0, "n0": 1200, "m0": 240, "grow": 1, "run_rule": 1}'
r g1r1_A100000 '{"arl0": 100000.0, "n0": 1200, "m0": 240, "grow": 1, "run_rule": 1}'
r r1_A100000   '{"arl0": 100000.0, "n0": 1200, "m0": 240, "run_rule": 1}'
r sw_A100000   '{"arl0": 100000.0, "n0": 1200, "m0": 240}'
echo grow done
