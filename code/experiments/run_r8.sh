#!/usr/bin/env bash
# Real drift under serial dependence: the benches "pamap" (PAMAP2) and "dalia" (PPG-DaLiA), scored once.
# The rules were written to results/r8_realdep_rule.md before any data was loaded.  Every detector keeps
# its frozen configuration of results/tuned.json.  The activity labels define the change points, so no
# detector receives them: the three label-based baselines cannot run, and DECK is compared with the 11
# label-free baselines of the main table.  The data-blind Clock is the reference.
# Data: deck/data_pamap2.py and deck/data_dalia.py (root DECK_REALDRIFT_ROOT).
# Records: results/raw/pamap__tuned.jsonl and results/raw/dalia__tuned.jsonl.
# Analysis: experiments/r8_realdep.py -> results/summary_realdep.json.
# KSWIN wraps river 0.27.0.  When river lives outside the main environment, pass an interpreter that has
# it as PYR, or put the folder that holds it on PYTHONPATH (the reported run did the latter after its first
# pass ended with 24 failed KSWIN jobs on PAMAP2, see results/r8_realdep_rule.md).
# Run from code/.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
DETS="DECK,WB-MMD,Raw-MMD,QuantTree,EI-kMeans,Scan-B,QT-EWMA,DriftLens,CTM,NEWMA,FoMED-TKDE,Clock"
log() { echo "$(date '+%F %H:%M') $*" >> $R/r8_realdep.log; }
log start
for b in pamap dalia; do
  "$PY" experiments/bench.py run --bench $b --mode tuned --dets "$DETS" --workers $W > $R/r8_realdep_$b.log 2>&1; log $b
  "$PYR" experiments/bench.py run --bench $b --mode tuned --dets KSWIN --workers $W > $R/r8_realdep_${b}_kswin.log 2>&1; log "$b KSWIN"
done
"$PY" experiments/r8_realdep.py > $R/r8_realdep_summary.log 2>&1; log "analysis exit"
