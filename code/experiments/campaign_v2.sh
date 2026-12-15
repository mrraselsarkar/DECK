#!/usr/bin/env bash
# DECK v2 test campaigns (run once, after the held-out retuning of 2026-12-04; run from code/).
# The records of the first submission stay in results/raw under det "DECK-v1".
# Prerequisite: python experiments/bench.py run --bench heldout --mode grid --dets DECK,QT-EWMA,QuantTree,EI-kMeans
set -u
PY="${PY:-python}"   # torch + CUDA (gpu-compute rule)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-10}"   # worker processes sharing the GPU
R=../results
ABL="DECK,DECK-single,DECK-iid,DECK-pw,DECK-1k"
NEW="QT-EWMA,QuantTree,EI-kMeans"
"$PY" experiments/analyze.py tune > $R/v2_tune.log 2>&1
"$PY" experiments/bench.py run --bench native --mode tuned --dets DECK,$NEW --workers $W > $R/v2_native.log 2>&1
"$PY" experiments/bench.py run --bench ar --mode default --dets $ABL,$NEW --workers $W > $R/v2_ar_default.log 2>&1
"$PY" experiments/bench.py run --bench usp --mode tuned --dets $ABL,$NEW --workers $W > $R/v2_usp.log 2>&1
NW=$W "$PY" experiments/tradeoff.py > $R/v2_tradeoff.log 2>&1
NW=$W "$PY" experiments/sensitivity.py > $R/v2_sensitivity.log 2>&1
"$PY" experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/v2_enc.log 2>&1
"$PY" experiments/downstream.py usp $W > $R/v2_downstream_usp.log 2>&1
echo "campaign_v2 exit" >> $R/v2_campaign.log
