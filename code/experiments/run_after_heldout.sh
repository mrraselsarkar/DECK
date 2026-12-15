#!/usr/bin/env bash
# Chain (run from code/): held-out grid extensions of the baselines (each grid extended once beyond
# every edge at which its optimum lay), retuning, the test campaign (run once), then the design pilots.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
# 1. wait for the GPU reruns of KSWIN and DriftLens
until grep -q "heldout rerun exit" $R/heldout_gpu_base.log 2>/dev/null; do sleep 60; done
log "heldout reruns done"
# 2. grid extensions (the runner skips finished configurations)
"$PY" experiments/bench.py run --bench heldout --mode grid --dets Raw-MMD,CTM,Scan-B,QuantTree,EI-kMeans,WB-MMD --workers $W > $R/heldout_gpu_ext.log 2>&1
"$PYR" experiments/bench.py run --bench heldout --mode grid --dets KSWIN,DriftLens --workers $W >> $R/heldout_gpu_ext.log 2>&1
until grep -q "done 2000 0.1" $R/qtewma_gpu_cache_N2000.log 2>/dev/null; do sleep 60; done
"$PY" experiments/bench.py run --bench heldout --mode grid --dets QT-EWMA --workers $W >> $R/heldout_gpu_ext.log 2>&1
log "grid extensions done"
# 3. retune
"$PY" experiments/analyze.py tune > $R/gpu_tune.log 2>&1
log "tune done"
# QT-EWMA thresholds of the trade-off study (A = 2,000 adds a table) in one process
"$PY" - <<'PYEOF' >> $R/gpu_tune.log 2>&1
import json, sys
sys.path.insert(0, ".")
from deck.baselines_recent import qtewma_threshold_table
p = json.load(open("../results/tuned.json"))["QT-EWMA"]
qtewma_threshold_table(32, int(p["N"]), float(p["lam"]), (2000.0, 5000.0, 20000.0, 100000.0), 1_000_000, 3000)
print("qtewma a2000 table ready", p)
PYEOF
# 4. test campaign; DECK selected the single rule on the held-out streams, so the switch is its ablation
ABL="DECK-switch,DECK-iid,DECK-pw,DECK-1k,DECK-v1" W=$W bash experiments/campaign_gpu.sh
# 5. design pilots
NW=$W bash experiments/pilots_gpu.sh
log "all done"
