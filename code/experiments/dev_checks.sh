#!/usr/bin/env bash
# Remaining design checks of DECK for the supplement table (held-out and development streams).
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-2}"
r() { "$PY" experiments/dev.py run --bench "$1" --label "$2" --det "$3" --params "$4" --workers $W; }
B='"arl0": 5000, "n0": 1200, "m0": 240'
r heldout r1_A5000   DECK  "{$B, \"run_rule\": 1}"
r heldout g1r1_A5000 DECK  "{$B, \"run_rule\": 1, \"grow\": 1}"
r dev     r1_A5000   DECK  "{$B, \"run_rule\": 1}"
r dev     g1r1_A5000 DECK  "{$B, \"run_rule\": 1, \"grow\": 1}"
r dev     loc240_A5000 DECKX "{$B, \"restart\": \"loc\", \"loc_margin\": 240}"
r dev     depS_A5000 DECKX "{$B, \"dep_geom\": \"samples\"}"
echo checks done
