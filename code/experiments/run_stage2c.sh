#!/usr/bin/env bash
# Second restart of the second tuning stage (run from code/).  Raw-MMD and WB-MMD at targets up to
# 2,500,000 hold most of the remaining GPU work, so they get their own runner beside the other
# label-free detectors.  The River runner and the Scan-B runner started earlier keep running; their
# bash process ids are passed as RIVER_PID and SCANB_PID and polled.  A last pass reruns any record
# that is missing, then the selection over all 80 realizations follows.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
RIVER=KSWIN,DriftLens,DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD
MMD=Raw-MMD,WB-MMD
REST=DECK,DECK-v1,EI-kMeans,NEWMA,CTM,FoMED-TKDE,QT-EWMA,QuantTree,Clock
log "stage 2 rebalanced: Raw-MMD and WB-MMD in their own runner"
"$PY" experiments/bench.py run --bench dev2 --mode top --dets $MMD --workers 3 > $R/stage2_m.log 2>&1 &
MP=$!
"$PY" experiments/bench.py run --bench dev2 --mode top --dets $REST --workers 3 > $R/stage2_d.log 2>&1 &
DP=$!
wait $MP
wait $DP
for p in ${RIVER_PID:-} ${SCANB_PID:-}; do
  while kill -0 "$p" 2>/dev/null; do sleep 30; done
done
log "stage 2 runners finished; last pass"
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets $RIVER --workers 4 > $R/stage2_r2.log 2>&1
"$PY" experiments/bench.py run --bench dev2 --mode top --dets Scan-B,$MMD,$REST --workers 4 > $R/stage2_2.log 2>&1
"$PY" experiments/stage2.py tune > $R/stage2_tune.log 2>&1
log "stage 2 done"
