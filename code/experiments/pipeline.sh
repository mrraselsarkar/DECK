#!/usr/bin/env bash
# Full experiment pipeline after the held-out tuning grid (run from code/).
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-19}"
UNSUP="DECK,Raw-MMD,WB-MMD,Scan-B,NEWMA,CTM,FoMED-TKDE,KSWIN,DriftLens"
SUP="DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD"
ABL="DECK-iid,DECK-pw,DECK-1k"
R=../results
$PY experiments/analyze.py tune > $R/tune.log 2>&1
$PY experiments/bench.py run --bench usp --mode tuned --dets $UNSUP,$SUP,$ABL --workers $W > $R/usp_tuned.log 2>&1
$PY experiments/bench.py run --bench ar --mode default --dets $UNSUP,$ABL --workers $W > $R/ar_default.log 2>&1
$PY experiments/bench.py run --bench native --mode tuned --dets $UNSUP,$SUP,$ABL --workers $W > $R/native_tuned.log 2>&1
$PY experiments/bench.py run --bench ar --mode tuned --dets $UNSUP,$ABL --workers $W > $R/ar_tuned.log 2>&1
$PY experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/enc_tuned.log 2>&1
NW=$W $PY experiments/tradeoff.py > $R/tradeoff.log 2>&1
$PY experiments/downstream.py usp $W > $R/downstream_usp.log 2>&1
NW=$W $PY experiments/sensitivity.py > $R/sensitivity.log 2>&1
NW=$W $PY experiments/pilot_blocks.py > $R/pilot/pilot_blocks.log 2>&1
NW=$W $PY experiments/pilot_geom.py > $R/pilot/pilot_geom.log 2>&1
echo "pipeline exit" >> $R/pipeline.log
