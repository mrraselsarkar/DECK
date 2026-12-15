#!/usr/bin/env bash
# ext7 (run from code/): one more grid step for the four detectors whose selected configuration lay on
# a grid edge after stage 2 while the last step toward that edge gained 0.01 or more in F1 over the
# 80 tuning realizations: Scan-B (A = 62,500,000), PH (delta = 0.0005), STEPD (window = 100) and
# HDDM-A (drift confidence 1e-5).  The other edge optima gained less than 0.01 on their last step
# (DECK branch 0 0.008, NEWMA 0.009, KSWIN 0.003, FoMED-TKDE 0.003) and stay as selected.
# Stage 1 on the held-out streams and stage 2 on the development streams run beside the test campaign
# (run_campaign_s2.sh, started without these four detectors).  tuned.json is rewritten only after
# the campaign has finished, so the campaign never reads a half-written file.  Then the four detectors
# are tested with their final configuration, and the trade-off and downstream studies are completed.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
EXT="PH,STEPD,HDDM-A"
log "ext7 start: Scan-B A=6.25e7, PH delta=0.0005, STEPD window=100, HDDM-A 1e-5"
"$PY" experiments/bench.py run --bench heldout --mode grid --dets Scan-B --workers 2 > $R/ext7_h.log 2>&1 &
HP=$!
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets $EXT --workers 4 > $R/ext7_hr.log 2>&1
wait $HP
"$PY" experiments/stage2.py select > $R/ext7_select.log 2>&1
"$PY" experiments/bench.py run --bench dev2 --mode top --dets Scan-B --workers 2 > $R/ext7_d.log 2>&1 &
DP=$!
"$PYR" experiments/bench.py run --bench dev2 --mode top --dets $EXT --workers 4 > $R/ext7_dr.log 2>&1
wait $DP
log "ext7 tuning runs finished; waiting for the test campaign"
until grep -q "campaign after stage 2: done" $R/gpu_campaign.log; do sleep 120; done
"$PY" experiments/stage2.py tune > $R/stage2_tune_ext7.log 2>&1
log "ext7 tuned"
"$PY" experiments/prune_records.py --arch=archive_ext7 > $R/prune_ext7.log 2>&1
"$PY" experiments/bench.py run --bench ar --mode default --dets Scan-B --workers 8 > $R/ext7_ar.log 2>&1
for b in usp native; do
  "$PY" experiments/bench.py run --bench $b --mode tuned --dets Scan-B --workers 8 > $R/ext7_$b.log 2>&1
  "$PYR" experiments/bench.py run --bench $b --mode tuned --dets $EXT --workers 8 >> $R/ext7_$b.log 2>&1
done
NW=8 "$PY" experiments/tradeoff.py > $R/ext7_tradeoff.log 2>&1
"$PY" experiments/downstream.py usp 8 > $R/ext7_downstream_usp.log 2>&1
log "ext7 test runs done"
