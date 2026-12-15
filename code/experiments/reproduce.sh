#!/usr/bin/env bash
# End-to-end reproduction of the paper on one CUDA GPU (run from code/).
# The original runs went through the same steps, split into resumable scripts (run_stage2*.sh,
# run_campaign_s2.sh, run_ext*.sh, run_final.sh) because the GPU was shared with other jobs.  bench.py and
# devloop.py skip every record that already exists, so this script can be restarted at any point.
# The grids in bench.py already contain the edge extensions of the paper (Section VI-A).
set -eu
PY="${PY:-python}"     # Python 3.12 with torch (CUDA build), numpy, scipy, pandas and river 0.27.0
W="${W:-8}"            # worker processes sharing the GPU
R=../results
D=$R/devloop
mkdir -p $R/pilot $D
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

$PY experiments/bench.py gen                                  # semi-synthetic held-out and test streams
$PY experiments/dev.py gen                                    # development streams (dev2, devnat)
$PY experiments/embed_chronos.py                              # Chronos-Bolt embeddings (encoder study)

# ---- tuning of the baselines (three stages; no test stream is read) ----
# stage 1: the full grid of every detector on the 32 held-out realizations
$PY experiments/bench.py run --bench heldout --mode grid --workers $W > $R/stage1.log 2>&1
# stage 2: the five best configurations on the 48 development realizations
$PY experiments/stage2.py select > $R/stage2_select.log 2>&1
$PY experiments/bench.py run --bench dev2 --mode top --workers $W > $R/stage2.log 2>&1
$PY experiments/stage2.py tune > $R/stage2_tune.log 2>&1     # stage-2 selection (results/tuned.json)
# stage 3: the same five configurations on the 14 native-order development realizations
$PY experiments/devloop.py top --workers $W > $D/top.log 2>&1
$PY experiments/stage3b.py > $D/stage3b.log 2>&1              # -> results/devloop/stage3_baselines.json

# ---- per-regime tuning of DECK (deck/var_v3.py:DECK3) on the same 94 realizations ----
$PY experiments/regimes3.py                                   # burn-in regime of every realization
$PY experiments/devloop.py refrun --sets devnat,ardev --workers $W > $D/refrun.log 2>&1
F=deck.var_v3:DECK3
for g in 0 1 2; do                                            # round 2: candidates of each regime
  $PY experiments/devloop.py run --tag r2_R$g --factory $F --regime $g --workers $W \
      --configs "$(cat $D/r2/R$g.json)" > $D/r2/R$g.log 2>&1
  $PY experiments/devloop.py run --tag r2_R$g --factory $F --regime $g --workers $W \
      --configs "$(cat $D/r2/E$g.json)" > $D/r2/E$g.log 2>&1
done
# round 3: window pairs and relevance thresholds of regime 0, regime 2 on the AR(1) development streams
$PY experiments/devloop.py run --tag r3_R0 --factory $F --regime 0 --workers $W \
    --configs "$(cat $D/r3/R0_windows.json)" > $D/r3/R0.log 2>&1
$PY experiments/devloop.py run --tag r3_R0rel --factory $F --regime 0 --workers $W \
    --configs "$(cat $D/r3/R0_rel.json)" > $D/r3/R0rel.log 2>&1
$PY experiments/devloop.py run --tag r3_R2ar --factory $F --regime 2 --sets ardev --workers $W \
    --configs "$(cat $D/r3/R2_ardev.json)" > $D/r3/R2ar.log 2>&1
$PY experiments/r3_rank2.py > $D/r3/rank2.log 2>&1           # selection of Theta_2
$PY experiments/devloop.py run --tag r3_frozen --factory $F --workers $W \
    --configs "$(cat $D/r3/deck3_frozen_r3_list.json)" > $D/r3/frozen.log 2>&1
$PY experiments/deck_tuning.py                                # -> results/summary_deck_tuning.json
# results/tuned_r3.json = stage-3 baselines + the frozen DECK of results/devloop/r3/deck3_frozen_r3.json;
# finalize_r3.py makes it results/tuned.json and keeps the two-regime DECK as "DECK-v2"
$PY experiments/finalize_r3.py

# ---- test campaigns, ablations and studies of the final DECK ----
ABL="DECK-2reg,DECK-nostats,DECK-1k,DECK-iid,DECK-pw,DECK-single,DECK-v2,DECK-v1" PY=$PY PYR=$PY W=$W \
  bash experiments/campaign_gpu.sh
NW=$W PY=$PY bash experiments/pilots_gpu.sh                   # design checks of the supplement
PY=$PY W=$W bash experiments/run_final.sh                     # ablations, trade-off, sensitivity,
                                                              # encoders and downstream study

# ---- fifth look: timer diagnosis, final design and confirmation benchmark ----
# The DECK of the steps above (key "DECK-v3") ran the dependent regimes at a target of 2,000, which puts
# the per-test level at its cap of 0.5.  The final design sets that target to 20,000 by rule and uses
# three gap lengths per block (results/tuned_r5.json).  It was checked on development data alone, then
# every detector was frozen and the confirmation benchmark (bench "conf", eight UCR datasets under
# DECK_UCR_ROOT) was scored once.  PYR is a Python with river 0.27.0 for the label-based detectors.
PYR="${PYR:-$PY}"
$PY experiments/devloop.py run --tag r5_new --factory $F --sets heldout,dev2,devnat --workers $W \
    --configs "@$D/r5_new_cfg.json" > $D/r5_new.log 2>&1
$PY experiments/devloop.py run --tag r5_ardev --factory $F --sets ardev --workers $W \
    --configs "@$D/r5_ardev_cfg.json" > $D/r5_ardev.log 2>&1
$PY experiments/devloop.py run --tag r5_devwide --factory $F --sets devwide --workers $W \
    --configs "@$D/r5_configs.json" > $D/r5_devwide.log 2>&1     # wide-gap development benchmark
$PY experiments/devloop.py refrun --dets Clock,WB-MMD --sets devwide --workers $W >> $D/r5_devwide.log 2>&1
$PY experiments/r5_checks.py > $D/r5_checks.log 2>&1          # design checks on development data
$PY experiments/timer_ceiling.py                              # best data-blind timer under both gap laws
$PYR experiments/bench.py run --bench conf --mode tuned --tuned $R/tuned_r5.json --workers $W \
    > $R/conf_campaign.log 2>&1                               # confirmation benchmark, scored once
$PY experiments/devloop.py run --tag r5_conf_frozen --factory $F --sets conf --workers $W \
    --configs "@$D/r5_frozen_cfg.json" >> $R/conf_campaign.log 2>&1   # look-4 design, for the ablation
$PY experiments/finalize_r5.py                                # final design becomes "DECK" in tuned.json
PY=$PY W=$W bash experiments/run_r5.sh                        # old benchmarks, ablations and studies again
$PY experiments/deck_final.py                                 # -> results/summary_deck_final.json

# ---- sixth design round: relevance screen of the unresolved regime (development data alone) ----
# The round started from a diagnosis of the look-5 records: on strongly dependent real streams the test
# rejected between the injected drifts.  Every choice below used development streams; the test benchmarks
# were then scored a sixth time (run_r6.sh), and the confirmation streams kept their alarms (regimes 0, 1).
$PY experiments/devnatwide.py gen                             # wide-gap native-order development streams (28)
$PY experiments/regimes3.py                                   # burn-in regime of every development stream
$PY experiments/devnatwide.py run --workers $W --dets DECK-v5,DECK-v3,Clock,WB-MMD,Raw-MMD,KSWIN,QuantTree,EI-kMeans,Scan-B,QT-EWMA,DriftLens,CTM,NEWMA,FoMED-TKDE > $D/devnatwide.log 2>&1
$PYR experiments/devnatwide.py run --workers $W --dets HDDM-W,ADWIN,HDDM-A >> $D/devnatwide.log 2>&1
$PY experiments/r6_effect.py --sets devnatwide,devnat,dev2,ardev > $D/r6_effect.log 2>&1   # effect sizes of adjacent windows
$PY experiments/r6_rules.py > $D/r6_rules.log 2>&1            # online threshold rules on these effect sizes
$PY experiments/devloop.py refrun --dets WB-MMD,Raw-MMD,Clock --sets dev3 --workers $W >> $D/refrun.log 2>&1
$PY experiments/devloop.py refrun --dets Raw-MMD --sets devwide --workers $W >> $D/r6_refrun.log 2>&1   # screen table, resampled group
S6=devnatwide,devnat,dev2,devwide,dev3,ardev
for t in r6b r6c r6d r6e r6f r6g r6h r6i; do                  # candidate grids of the regime (r6h holds the final one)
  $PY experiments/devloop.py run --tag $t --factory $F --sets $S6 --regime 2 --workers $W       --configs "@$D/${t}_cfg.json" > $D/$t.log 2>&1
done
$PY experiments/devloop.py run --tag r6_filt --factory $F --sets devnatwide,devnat,dev2,devwide --regime 2     --workers $W --configs "@$D/r6_cfg.json" > $D/r6_filt.log 2>&1
$PY experiments/devloop.py run --tag r6_filt_ar --factory $F --sets ardev --regime 2 --workers $W     --configs "@$D/r6_ar_cfg.json" >> $D/r6_filt.log 2>&1
$PY experiments/r6_select.py r6h,r6i > $D/r6_select.log 2>&1  # pre-declared selection score and null constraint
$PY experiments/null_check.py --det DECK3 --params @$D/r6_ardev_old_cfg.json --phis 0.9,0.95 --seeds 60-99     --workers $W --tag r6old > $D/r6_null.log 2>&1            # fresh null streams, look-5 design
$PY experiments/null_check.py --det DECK3 --params @$D/r6_ardev_cfg.json --phis 0.9,0.95 --seeds 60-99     --workers $W --tag r6veto > $D/r6_null_veto.log 2>&1      # fresh null streams, final design
$PY experiments/finalize_r6.py                                # final design becomes "DECK"; look 5 becomes "DECK-v5"
PY=$PY W=$W bash experiments/run_r6.sh                        # sixth look: test benchmarks, ablations and studies
$PY experiments/devnatwide.py run --workers $W --dets DECK >> $D/devnatwide.log 2>&1
$PY experiments/devnatwide.py board > $D/devnatwide_board.txt
$PY experiments/devloop.py run --tag r6_new --factory $F --sets heldout,dev2,devnat --workers $W     --configs "@$D/r6_new_cfg.json" > $D/r6_new.log 2>&1      # final design on every development set
$PY experiments/devloop.py run --tag r6_devwide --factory $F --sets devwide --workers $W     --configs "@$D/r6_new_cfg.json" > $D/r6_devwide.log 2>&1
$PY experiments/devloop.py run --tag r6_ardev --factory $F --sets ardev --workers $W     --configs "@$D/r6_ardev_cfg.json" > $D/r6_ardev.log 2>&1
$PY experiments/deck_r6.py                                    # -> results/summary_deck_r6.json
$PY experiments/ablation_tests.py                             # -> results/summary_ablation_tests.json
$PY experiments/block_efficiency.py                           # AR(1) block efficiency (supplement table)

# real drift under serial dependence (PAMAP2 and PPG-DaLiA under DECK_REALDRIFT_ROOT), scored once
PY="$PY" PYR="$PYR" W=$W bash experiments/run_r8.sh        # -> results/summary_realdep.json

$PY experiments/make_tables.py                                # every table of the paper and supplement
$PY figures/fig_results.py                                    # result figures (validity, trade-off)
$PY figures/fig_overview.py                                   # overview figure
