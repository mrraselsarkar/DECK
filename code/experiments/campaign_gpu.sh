#!/usr/bin/env bash
# DECK v2 test campaigns on the GPU (gpu-compute rule; run from code/, once, after the held-out retuning).
# Every label-free detector is rerun with the torch code; CPU-made records were archived as "<det>-cpu".
# The label-based River detectors (DDM, EDDM, ADWIN, HDDM-A, HDDM-W, PH, STEPD) update one scalar per
# sample and run on the CPU (device "cpu"); the AR streams carry no labels, so they skip those.
# Clock is the data-blind reference (an alarm every P samples).
# Prerequisite: held-out grids of every label-free detector on the GPU, then analyze.py tune.
set -u
PY="${PY:-python}"   # torch 2.11 + CUDA 12.8, NumPy 2.4.6
# KSWIN and DriftLens need river 0.27.0, which the shared venv lacks: PYR has the same torch, CUDA
# and NumPy builds plus river.
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"   # worker processes sharing the GPU (16 GB; other projects may use it too)
R=../results
# LF and SUP may be narrowed from the environment, e.g. while a detector's grid is being extended
LF="${LF:-DECK,Raw-MMD,WB-MMD,Scan-B,NEWMA,CTM,FoMED-TKDE,QT-EWMA,QuantTree,EI-kMeans}"
LR="KSWIN,DriftLens"
SUP="${SUP:-DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD}"
REF="Clock"
ABL="${ABL:-DECK-single,DECK-switch,DECK-iid,DECK-pw,DECK-1k,DECK-v1}"   # the rule DECK did not select is its ablation
ARL="DECK,Raw-MMD,WB-MMD,Scan-B,NEWMA,CTM,QT-EWMA,QuantTree,EI-kMeans,FoMED-TKDE"
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log start
"$PY" experiments/bench.py run --bench ar --mode default --dets $ARL,$ABL --workers $W > $R/gpu_ar_default.log 2>&1; log ar
"$PYR" experiments/bench.py run --bench ar --mode default --dets $LR --workers $W > $R/gpu_ar_default_r.log 2>&1; log ar-river
"$PY" experiments/bench.py run --bench usp --mode tuned --dets $LF,$REF,$ABL --workers $W > $R/gpu_usp.log 2>&1; log usp
"$PYR" experiments/bench.py run --bench usp --mode tuned --dets $LR,$SUP --workers $W > $R/gpu_usp_r.log 2>&1; log usp-river
"$PY" experiments/bench.py run --bench native --mode tuned --dets $LF,$REF --workers $W > $R/gpu_native.log 2>&1
"$PYR" experiments/bench.py run --bench native --mode tuned --dets $LR,$SUP --workers $W >> $R/gpu_native.log 2>&1; log native
NW=$W "$PY" experiments/tradeoff.py > $R/gpu_tradeoff.log 2>&1; log tradeoff
NW=$W "$PY" experiments/sensitivity.py > $R/gpu_sensitivity.log 2>&1; log sensitivity
"$PY" experiments/bench.py run --bench enc --mode tuned --dets DECK@raw,DECK@pca32,DECK@rp64,DECK@tiny,DECK@mini,DECK@small,DECK@base --workers $W > $R/gpu_enc.log 2>&1; log enc
"$PY" experiments/downstream.py usp $W > $R/gpu_downstream_usp.log 2>&1; log downstream-usp
log "campaign exit"
