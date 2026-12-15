#!/usr/bin/env bash
# Full rerun after the change to random change spacing (run from code/).  With the fixed spacing of
# the first version, QuantTree and WB-MMD selected configurations that fire at a fixed cycle locked
# onto the change times (held-out F1 = 1.000 for QuantTree).  Every stream with injected drift was
# regenerated; the held-out grids of every detector, the tuning, the test campaign and the pilots
# are rerun once.  The earlier results are in ../results/archive_fixedspacing.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "random-spacing rerun start"
"$PY" experiments/bench.py gen --workers $W > $R/rs_gen.log 2>&1; log "streams generated"
# Chronos embeddings of the new streams (GPU), needed by the encoder study only
"$PY" experiments/embed_chronos.py > $R/rs_embed.log 2>&1 &
EMB=$!
# held-out grids: DECK first, the slow A = 500,000 grids last
"$PY" experiments/bench.py run --bench heldout --mode grid --dets Clock,DECK,DECK-v1,Scan-B,NEWMA,FoMED-TKDE,EI-kMeans,QT-EWMA,QuantTree,CTM,Raw-MMD,WB-MMD --workers $W > $R/rs_heldout.log 2>&1
log "held-out grids (shared venv) done"
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets KSWIN,DriftLens,DDM,EDDM,ADWIN,HDDM-A,HDDM-W,PH,STEPD --workers $W > $R/rs_heldout_r.log 2>&1
log "held-out grids (river venv) done"
"$PY" experiments/analyze.py tune > $R/gpu_tune.log 2>&1; log "tune done"
# QT-EWMA thresholds of the selected (N, lambda) for every target of the trade-off study, in one process
"$PY" - <<'PYEOF' >> $R/gpu_tune.log 2>&1
import json, sys
sys.path.insert(0, ".")
from deck.baselines_recent import qtewma_threshold_table
p = json.load(open("../results/tuned.json"))["QT-EWMA"]
qtewma_threshold_table(32, int(p["N"]), float(p["lam"]), (2000.0, 5000.0, 20000.0, 100000.0), 1_000_000, 3000)
print("qtewma tables ready", p)
PYEOF
# the alarm rule DECK did not select is its ablation
RULE=$("$PY" -c "import json; print(json.load(open('../results/tuned.json'))['DECK'].get('run_rule', 0))")
if [ "$RULE" = "1" ]; then OTHER=DECK-switch; else OTHER=DECK-single; fi
log "DECK rule $RULE, ablation $OTHER"
wait $EMB; log "embeddings done"
ABL="$OTHER,DECK-iid,DECK-pw,DECK-1k,DECK-v1" W=$W PYR="$PYR" bash experiments/campaign_gpu.sh
NW=$W bash experiments/pilots_gpu.sh
log "all done"
