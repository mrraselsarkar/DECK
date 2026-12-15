#!/usr/bin/env bash
# Restart of the second tuning stage (run from code/).  Scan-B with B0 = 400 or 600 holds about 4 GB
# of GPU memory per job (chunk of 128 steps x 5 blocks x B0^2 kernel entries), so it runs with two
# workers beside the other detectors; eight at once overflowed the 16 GB GPU into system RAM.
# Finished records are skipped (bench.py resumes), and a last pass reruns any record that is missing.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
RIVER=KSWIN,DriftLens,DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD
REST=Raw-MMD,WB-MMD,DECK,DECK-v1,EI-kMeans,NEWMA,CTM,FoMED-TKDE,QT-EWMA,QuantTree,Clock
log "stage 2 restart: Scan-B at 2 workers (GPU memory)"
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets $RIVER --workers 4 > $R/stage2_r.log 2>&1 &
RP=$!
"$PY" experiments/bench.py run --bench dev2 --mode top --dets Scan-B --workers 2 > $R/stage2_s.log 2>&1 &
SP=$!
"$PY" experiments/bench.py run --bench dev2 --mode top --dets $REST --workers 4 > $R/stage2.log 2>&1
wait $RP
wait $SP
# last pass: anything lost (for example an interleaved line) runs again
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets $RIVER --workers 4 > $R/stage2_r2.log 2>&1
"$PY" experiments/bench.py run --bench dev2 --mode top --dets Scan-B,$REST --workers 2 > $R/stage2_2.log 2>&1
"$PY" experiments/stage2.py tune > $R/stage2_tune.log 2>&1
log "stage 2 done"
