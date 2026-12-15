#!/usr/bin/env bash
# One further grid round for label-based River detectors (run from code/): stage 1 on the held-out
# streams, the top-5 selection and stage 2 on the development streams.  The final selection
# (stage2.py tune) runs in run_ext7.sh after the test campaign.  Usage: TAG=ext8 DETS=STEPD,HDDM-A bash ...
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "$TAG start: $DETS"
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets $DETS --workers 4 > $R/${TAG}_h.log 2>&1
"$PY" experiments/stage2.py select > $R/${TAG}_select.log 2>&1
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets $DETS --workers 4 > $R/${TAG}_d.log 2>&1
log "$TAG tuning runs finished"
