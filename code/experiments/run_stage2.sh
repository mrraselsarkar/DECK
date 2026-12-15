#!/usr/bin/env bash
# Second tuning stage for every detector (run from code/): the top-5 held-out configurations of
# each detector (of each burn-in branch for DECK) on the 48 development realizations, then the
# selection over all 80 realizations (experiments/stage2.py).
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "stage 2 start"
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets KSWIN,DriftLens,DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD --workers 4 > $R/stage2_r.log 2>&1 &
RP=$!
"$PY" experiments/bench.py run --bench dev2 --mode top --dets Scan-B,Raw-MMD,WB-MMD,DECK,DECK-v1,EI-kMeans,NEWMA,CTM,FoMED-TKDE,QT-EWMA,QuantTree,Clock --workers 8 > $R/stage2.log 2>&1
wait $RP
"$PY" experiments/stage2.py tune > $R/stage2_tune.log 2>&1
log "stage 2 done"
