#!/usr/bin/env bash
# Reference runs on the development streams: the held-out-tuned configurations of DECK and of
# the strongest baselines (run from code/).
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="${W:-4}"
for det in DECK WB-MMD QuantTree Clock EI-kMeans Raw-MMD; do
  P=$("$PY" -c "import json; print(json.dumps(json.load(open('../results/tuned.json'))['$det']))")
  "$PY" experiments/dev.py run --bench dev --label "$det@tuned" --det "$det" --params "$P" --workers $W
done
echo refs done
