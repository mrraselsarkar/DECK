#!/usr/bin/env bash
# Fifth test look: the corrected DECK (experiments/finalize_r5.py) on the existing test benchmarks,
# its ablations on every benchmark including the confirmation benchmark, and every study that used
# the fourth-look DECK.  Run from code/ after finalize_r5.py.  The baseline records already exist.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-6}"
R=../results
ABL="DECK-u1,DECK-2reg,DECK-nostats,DECK-1k,DECK-iid,DECK-pw,DECK-single"
log() { echo "$(date '+%F %H:%M') $*" >> $R/r5_campaign.log; }
log start
"$PY" experiments/bench.py run --bench usp --mode tuned --dets DECK --workers $W > $R/r5_usp_deck.log 2>&1; log usp-deck
"$PY" experiments/bench.py run --bench native --mode tuned --dets DECK,$ABL --workers $W > $R/r5_native.log 2>&1; log native
"$PY" experiments/bench.py run --bench ar --mode default --dets DECK,$ABL --workers $W > $R/r5_ar.log 2>&1; log ar
"$PY" experiments/bench.py run --bench conf --mode tuned --dets $ABL,DECK-v2,DECK-v1 --workers $W > $R/r5_conf_abl.log 2>&1; log conf-ablations
"$PY" experiments/bench.py run --bench usp --mode tuned --dets $ABL --workers $W > $R/r5_usp_abl.log 2>&1; log usp-ablations
NW=$W "$PY" experiments/tradeoff.py > $R/r5_tradeoff.log 2>&1; log tradeoff
NW=$W "$PY" experiments/pilot_v2_null.py deck > $R/pilot/r5_pilot_null.log 2>&1; log pilot-null
NW=$W "$PY" experiments/sensitivity.py > $R/r5_sens.log 2>&1; log sensitivity
"$PY" experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/r5_enc.log 2>&1; log enc
"$PY" experiments/downstream.py usp $W > $R/r5_downstream_usp.log 2>&1; log downstream-usp
log "campaign exit"
