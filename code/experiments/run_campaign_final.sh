#!/usr/bin/env bash
# Test campaign (run once) and design pilots after the final held-out retuning (run from code/).
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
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
log "final campaign: DECK rule $RULE, ablation $OTHER"
ABL="$OTHER,DECK-iid,DECK-pw,DECK-1k,DECK-v1" W=$W PYR="$PYR" bash experiments/campaign_gpu.sh
NW=$W bash experiments/pilots_gpu.sh
log "all done"
