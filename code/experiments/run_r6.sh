#!/usr/bin/env bash
# Sixth test look: the final DECK (relevance screen in the unresolved regime; experiments/finalize_r6.py)
# on every test benchmark, its ablations where the change can act, and every study that used DECK.
# Run from code/ after finalize_r6.py.  The baseline records already exist.  Streams outside the
# unresolved regime keep the alarms of the fifth look; experiments/r6_verify.py checks this.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-6}"
R=../results
ABL="DECK-u1,DECK-2reg,DECK-nostats,DECK-1k,DECK-iid,DECK-pw,DECK-single"
log() { echo "$(date '+%F %H:%M') $*" >> $R/r6_campaign.log; }
log start
"$PY" experiments/bench.py run --bench native --mode tuned --dets DECK,$ABL --workers $W > $R/r6_native.log 2>&1; log native
"$PY" experiments/bench.py run --bench ar --mode default --dets DECK,$ABL --workers $W > $R/r6_ar.log 2>&1; log ar
"$PY" experiments/bench.py run --bench usp --mode tuned --dets DECK --workers $W > $R/r6_usp_deck.log 2>&1; log usp-deck
"$PY" experiments/bench.py run --bench conf --mode tuned --dets DECK --workers $W > $R/r6_conf_deck.log 2>&1; log conf-deck
"$PY" experiments/r6_verify.py > $R/r6_verify.log 2>&1; log verify
"$PY" experiments/bench.py run --bench usp --mode tuned --dets $ABL --workers $W > $R/r6_usp_abl.log 2>&1; log usp-ablations
"$PY" experiments/bench.py run --bench conf --mode tuned --dets $ABL --workers $W > $R/r6_conf_abl.log 2>&1; log conf-ablations
"$PY" experiments/r6_verify.py --spot 6 > $R/r6_verify_spot.log 2>&1; log verify-spot
NW=$W "$PY" experiments/tradeoff.py > $R/r6_tradeoff.log 2>&1; log tradeoff
NW=$W "$PY" experiments/pilot_v2_null.py deck > $R/pilot/r6_pilot_null.log 2>&1; log pilot-null
NW=$W "$PY" experiments/sensitivity.py > $R/r6_sens.log 2>&1; log sensitivity
"$PY" experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/r6_enc.log 2>&1; log enc
"$PY" experiments/downstream.py usp $W > $R/r6_downstream_usp.log 2>&1; log downstream-usp
log "campaign exit"
