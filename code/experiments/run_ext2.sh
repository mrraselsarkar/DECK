#!/usr/bin/env bash
# Second round of held-out grid extensions (run from code/).  After the change to random change times
# the retuned optima of several detectors lay on a grid edge; every such grid gets one more step beyond
# that edge ("ext2" blocks in bench.grid and baselines_classic.GRIDS), DECK included.  The runner skips
# finished configurations, so the earlier held-out runs are reused.  Ends with the retuning.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "ext2 start"
# QT-EWMA thresholds for the reference size N = 3,000 (GPU Monte Carlo), next to the other grids
"$PY" experiments/prewarm_qtewma.py 3000 > $R/qtewma_gpu_cache_N3000.log 2>&1 &
QT=$!
"$PY" experiments/bench.py run --bench heldout --mode grid --dets DECK,NEWMA,FoMED-TKDE,Scan-B,EI-kMeans,Raw-MMD --workers $W > $R/ext2_heldout.log 2>&1
wait $QT
"$PY" experiments/bench.py run --bench heldout --mode grid --dets QT-EWMA --workers $W >> $R/ext2_heldout.log 2>&1
log "ext2 grids (shared venv) done"
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets KSWIN,DriftLens,DDM,EDDM,HDDM-A,HDDM-W,PH,STEPD --workers $W > $R/ext2_heldout_r.log 2>&1
log "ext2 grids (river venv) done"
"$PY" experiments/analyze.py tune > $R/gpu_tune.log 2>&1
log "ext2 tune done"
