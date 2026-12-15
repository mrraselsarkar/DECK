#!/usr/bin/env bash
# Design pilots reported in the supplement, rerun on the GPU (run from code/).
# pilot_blocks and pilot_geom keep the settings of the first revision (they set them explicitly);
# pilot_balanced and pilot_v2_null study the final design.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NW="${NW:-10}"
R=../results/pilot
"$PY" experiments/pilot_v2_null.py > $R/pilot_v2_null.log 2>&1
"$PY" experiments/pilot_blocks.py > $R/pilot_blocks_gpu.log 2>&1
"$PY" experiments/pilot_geom.py > $R/pilot_geom_gpu.log 2>&1
echo "pilots exit $(date +%H:%M)" >> $R/pilot_v2_null.log
