#!/usr/bin/env bash
# Test campaign after the second tuning stage (run from code/, once, after experiments/stage2.py tune).
# prune_records.py keeps the test records whose configuration equals the new tuned one (and relabels
# old DECK records that equal the configuration of the ablation DECK-one); bench.py then reruns
# exactly the missing records.  The ablations of DECK are the rule it did not select, one
# configuration for all streams (DECK-one), b = 1, the Politis-White block, one kernel and the
# detector of the first revision.
set -u
PY="${PY:-python}"
PYR="${PYR:-$PY}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-8}"
R=../results
log() { echo "$(date +%H:%M) $*" >> $R/gpu_campaign.log; }
log "campaign after stage 2: start"
"$PY" experiments/prune_records.py > $R/prune.log 2>&1; log "records pruned"
# QT-EWMA thresholds of the selected (N, lambda) for every target of the trade-off study
"$PY" - <<'PYEOF' >> $R/gpu_tune.log 2>&1
import json, sys
sys.path.insert(0, ".")
from deck.baselines_recent import qtewma_threshold_table
p = json.load(open("../results/tuned.json"))["QT-EWMA"]
qtewma_threshold_table(32, int(p["N"]), float(p["lam"]), (2000.0, 5000.0, 20000.0, 100000.0), 1_000_000, 3000)
print("qtewma tables ready", p)
PYEOF
RULE=$("$PY" -c "import json; print(json.load(open('../results/tuned.json'))['DECK'].get('run_rule', 0))")
if [ "$RULE" = "1" ]; then OTHER=DECK-switch; else OTHER=DECK-single; fi
log "DECK rule $RULE, ablations $OTHER and DECK-one"
# Scan-B, PH, STEPD and HDDM-A get one more grid step (run_ext7.sh), which tests them afterwards
LF="DECK,Raw-MMD,WB-MMD,NEWMA,CTM,FoMED-TKDE,QT-EWMA,QuantTree,EI-kMeans" SUP="DDM,EDDM,ADWIN,HDDM-W" \
ABL="$OTHER,DECK-one,DECK-iid,DECK-pw,DECK-1k,DECK-v1" W=$W PYR="$PYR" bash experiments/campaign_gpu.sh
NW=$W bash experiments/pilots_gpu.sh
log "campaign after stage 2: done"
