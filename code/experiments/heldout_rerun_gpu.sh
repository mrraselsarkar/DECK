#!/usr/bin/env bash
# Held-out grids of the ported label-free baselines on the GPU (run from code/).
# Their CPU-made held-out records were archived as "<det>-cpu" first.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"   # an environment with river 0.27.0 for KSWIN and DriftLens
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-10}"
R=../results
"$PY" experiments/bench.py run --bench heldout --mode grid --dets Raw-MMD,DECK-v1,Scan-B,NEWMA,CTM,FoMED-TKDE,WB-MMD --workers $W > $R/heldout_gpu_base.log 2>&1
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets KSWIN,DriftLens --workers $W > $R/heldout_gpu_river.log 2>&1
echo "heldout rerun exit $(date +%H:%M)" >> $R/heldout_gpu_base.log
