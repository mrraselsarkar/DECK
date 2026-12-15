#!/usr/bin/env bash
# Development runs of the remaining single-configuration candidates.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
r() { "$PY" experiments/dev.py run --bench dev --label "$1" --det DECKX --params "$2" --workers $W; }
r "base_A20000" '{"arl0": 20000, "n0": 1200, "m0": 240}'
r "esr_A5000" '{"arl0": 5000, "n0": 1200, "m0": 240, "rule": "esr"}'
echo sweep3 done
