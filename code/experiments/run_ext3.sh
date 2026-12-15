#!/usr/bin/env bash
# Third round of held-out grid extensions (run from code/): every grid whose optimum still lay on an edge
# after run_ext2.sh, unless the edge is a domain bound or the last step raised the held-out F1 by less
# than 0.01.  Ends with the retuning.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "ext3 start"
"$PY" experiments/bench.py run --bench heldout --mode grid --dets NEWMA,Scan-B --workers $W > $R/ext3_heldout.log 2>&1
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets KSWIN,DDM,HDDM-A,HDDM-W --workers $W > $R/ext3_heldout_r.log 2>&1
"$PY" experiments/analyze.py tune > $R/gpu_tune.log 2>&1
log "ext3 tune done"
