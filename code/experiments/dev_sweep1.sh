#!/usr/bin/env bash
# Development sweep 1: DECK design variants on the held-out and the development streams.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
r() { "$PY" experiments/dev.py run --bench "$1" --label "$2" --det DECKX --params "$3" --workers $W; }
for BENCH in heldout dev; do
 for A in 5000 20000; do
  B="\"arl0\": $A, \"n0\": 1200, \"m0\": 240"
  r $BENCH "base_A$A"        "{$B}"
  r $BENCH "loc0_A$A"        "{$B, \"restart\": \"loc\"}"
  r $BENCH "loc240_A$A"      "{$B, \"restart\": \"loc\", \"loc_margin\": 240}"
  r $BENCH "esr_A$A"         "{$B, \"rule\": \"esr\"}"
  r $BENCH "esrk_A$A"        "{$B, \"rule\": \"esr\", \"cal\": \"kappa\"}"
  r $BENCH "depS_A$A"        "{$B, \"dep_geom\": \"samples\"}"
  r $BENCH "esr_loc240_A$A"  "{$B, \"rule\": \"esr\", \"restart\": \"loc\", \"loc_margin\": 240}"
 done
done
echo sweep1 done
