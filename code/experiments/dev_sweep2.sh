#!/usr/bin/env bash
# Development sweep 2: used fraction of the gapped blocks and the growing reference.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
r() { "$PY" experiments/dev.py run --bench "$1" --label "$2" --det "$3" --params "$4" --workers $W; }
for BENCH in heldout dev; do
 for A in 5000 20000; do
  B="\"arl0\": $A, \"n0\": 1200, \"m0\": 240"
  r $BENCH "ru2_A$A"   DECKX "{$B, \"r_used\": 2.0}"
  r $BENCH "ru3_A$A"   DECKX "{$B, \"r_used\": 3.0}"
  r $BENCH "grow1_A$A" DECK  "{$B, \"grow\": 1}"
  r $BENCH "grow2_A$A" DECK  "{$B, \"grow\": 2}"
 done
done
echo sweep2 done
