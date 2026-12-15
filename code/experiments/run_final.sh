#!/usr/bin/env bash
# Studies of the final DECK (round 3; run from code/ after experiments/finalize_r3.py).
# The test records of DECK and of every baseline already exist (results/raw/*__tuned.jsonl and
# ar__default.jsonl); bench.py skips them.  This script adds the ablations, which are now defined on the
# final DECK, and reruns every study that used the two-regime detector.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-6}"
R=../results
ABL="DECK-2reg,DECK-nostats,DECK-1k,DECK-iid,DECK-pw,DECK-single"
log() { echo "$(date +%H:%M) $*" >> $R/final_campaign.log; }
log start
"$PY" experiments/bench.py run --bench ar --mode default --dets $ABL --workers $W > $R/final_ar.log 2>&1; log ar
"$PY" experiments/bench.py run --bench native --mode tuned --dets $ABL --workers $W > $R/final_native.log 2>&1; log native
"$PY" experiments/bench.py run --bench usp --mode tuned --dets $ABL --workers $W > $R/final_usp.log 2>&1; log usp
NW=$W "$PY" experiments/tradeoff.py > $R/final_tradeoff.log 2>&1; log tradeoff
NW=$W "$PY" experiments/pilot_v2_null.py deck > $R/pilot/final_pilot_null.log 2>&1; log pilot-null
NW=$W "$PY" experiments/sensitivity.py > $R/final_sens.log 2>&1; log sensitivity
"$PY" experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/final_enc.log 2>&1; log enc
"$PY" experiments/downstream.py usp $W > $R/final_downstream_usp.log 2>&1; log downstream-usp
log "campaign exit"
