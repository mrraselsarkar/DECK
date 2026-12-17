# DECK: label-free drift detection for temporally dependent streams

Code for the paper *DECK: Label-Free Drift Detection in Dependent Data Streams With
Run-Length Control* (Sarkar, Ferdaus, Turan, Mo, Chakrabortty).

DECK compares a reference window with consecutive current windows using a multi-kernel MMD statistic
calibrated by an exact permutation test over **gapped blocks** of the pooled windows. The kernel family holds
Gaussian kernels at five bandwidths and, per configuration, kernels on features whitened on the burn-in
(`lin`: whitened mean difference, `cov`: whitened second moments, `wg`: Gaussian kernels on whitened
features). The gap `g` comes from a burn-in of at least 1,200 samples (correlogram cut-off and integrated
autocorrelation time). Each block keeps `u` samples and drops the last `g`; the used part `u` is up to
three gaps long (`r_used=3`), as far as the windows still admit `20/alpha` distinct block assignments. An alarm needs `r` consecutive rejections, and the per-test level `alpha`
solves `sum_{k=1..r} alpha^(-k) = (A - n) / m` for a target in-control average run length `A` (for `r = 1`,
`alpha = m / (A - n)`, capped at 0.5). This guarantees `ARL0 >= A` on i.i.d. and q-dependent streams whose
gap is at least q. The dependence switch sets `r = 2` when the burn-in finds no serial dependence and
`r = 1` otherwise. The verdict of the burn-in also selects one of three configurations: regime 0 (no
dependence found), regime 1 (dependence with a resolved range) and regime 2 (dependence whose correlogram
has no cut-off within the searched lags).

In regime 2 a **relevance screen** decides which rejections become alarms. Recorded-order streams of this
regime drift slowly between their change points, and a test of exact equality rejects that background
movement. The screen fits an AR(1) filter per feature on the burn-in, slides adjacent windows of `vn` and
`vm` residuals with step `vstep * vm`, and takes the largest unbiased Gaussian MMD^2 over the bandwidths as
effect size. A boundary is flagged when its effect size exceeds `vk` times the `vq`-quantile of all earlier
effect sizes of the stream. A rejection without a flagged boundary in or just before its current window is
discarded, and monitoring continues with the same reference. The screen can remove alarms but cannot add
any, so the first alarm after a restart never comes before the first rejection of the unchanged test.

## Quick start

```python
import numpy as np
from deck.var_v3 import DECK3

X = np.random.default_rng(0).standard_normal((20000, 20))   # your stream, one row per sample
X[10000:, :3] += 1.0                                         # a change at t = 10,000
det = DECK3(arl0=20000)           # one false alarm per 20,000 samples on a stationary stream
alarms = det.run(X)               # sample indices of the alarms
print(alarms)
```

The configuration selected in the tuning of the paper (`results/tuned.json`, key `DECK`) is

```python
det = DECK3(arl0=500000, n0=800, m0=400, ref_cur_ratio=1, stats="lin,cov,wg", r_used=3,   # regime 0
            dep=dict(arl0=20000, n0=1000, m0=400, ref_cur_ratio=1, stats="lin,cov"),      # regime 1
            ld=dict(arl0=20000, n0=600, m0=300, ref_cur_ratio=1, stats="lin,cov",         # regime 2
                    veto="ar", vp=1, vn=600, vm=300, vstep=0.25, vq=0.85, vk=1.5, vk0=8, vback=1.0))
```

The tuning had selected a target of 2,000 for regimes 1 and 2, which puts the per-test level at its cap of
0.5. On development data that design raised 69% of its alarms at the first test after a restart and was
matched by a data-blind timer with its own period (`experiments/deck_final.py`). The final design sets the
target of both regimes to 20,000 by rule and lengthens the used part; the earlier design is kept as
`DECK-v3` in `results/tuned.json`. Keep the target several times above `n + m`: a level near 0.5 turns any
windowed detector into a timer.

The relevance screen of regime 2 came from a sixth design round on development data
(`experiments/deck_r6.py`, `experiments/r6_select.py`). The design without the screen is kept as `DECK-v5`
in `results/tuned.json`. Variants that were scored and not adopted remain in `deck/var_v3.py` as inert
options (`filt`, `step`, `relq`, `confirm`); one of them, a test on the AR residuals themselves, scored
highest on development streams but exceeded its false-alarm target on fresh null AR(1) streams.

`run_rule=0` (the default) is the dependence switch. CUDA is required: the kernel computations run on the
GPU in float64, and the detector stops with an error when no CUDA device is visible. The two-regime detector
of the previous design is `deck.core.DECK` (key `DECK-v2` in `results/tuned.json`).

Main options of `DECK3`:

| argument | meaning | default |
|---|---|---|
| `arl0` | target in-control average run length `A` (samples) | 20000 |
| `n0`, `m0` | samples of the reference and current window that enter each test; under dependence the windows lengthen by `b/u` | 300, 60 |
| `stats` | whitened kernels added to the Gaussian family: any of `lin`, `cov`, `wg` | `""` |
| `dep`, `ld` | overrides for regime 1 and regime 2 (keys `arl0`, `n0`, `m0`, `ref_cur_ratio`, `stats`, ...) | `None` |
| `ld["veto"]` | `"ar"` turns on the relevance screen of regime 2 (`vn`, `vm`, `vstep`, `vq`, `vk`, `vk0`, `vback`) | off |
| `block` | `"auto"` (gap rule of the paper), `"pw"` (Politis–White length, ablation) or an integer | `"auto"` |
| `c_gap` | gap constant `c_g` | 1.5 |
| `r_used` | used part of a block in gap lengths (reduced automatically when too few blocks remain) | 1 |
| `bw_mults` | Gaussian bandwidth multipliers of the pooled median | (1/4, 1/2, 1, 2, 4) |
| `encoder` | `None`, `"pca:d"` or `"rp:d"`; learned encoders: pass embeddings as `X` | `None` |

## Layout

The scripts live in `code/` and read and write `results/`. Run every command from `code/`.

```
deck/            detector (var_v3.py: final DECK; core.py: block test, burn-in, two-regime DECK),
                 baselines, stream generators, metrics, online learner
experiments/     bench.py (all campaigns, resumable), analyze.py (tuning, ranks, tests),
                 make_tables.py, tradeoff.py, sensitivity.py, downstream.py, embed_chronos.py,
                 stage2.py and stage3b.py (tuning stages of the baselines), dev.py and devloop.py
                 (development streams and DECK candidates), deck_tuning.py and r3_rank2.py (per-regime
                 tuning of DECK), finalize_r3.py, run_final.sh, pilot_*.py (design checks),
                 deck_final.py (timer diagnosis and development evidence of the final design),
                 r5_checks.py and r5_board.py (design checks), timer_ceiling.py, block_efficiency.py,
                 finalize_r5.py and run_r5.sh (fifth look on every benchmark), conf_board.py
                 (confirmation benchmark), ablation_tests.py (paired tests of the ablations),
                 devnatwide.py (wide-gap native-order development benchmark), regimes3.py, r6_effect.py,
                 r6_rules.py, r6_board.py and r6_select.py (sixth design round: relevance screen),
                 null_check.py (fresh null AR(1) streams), deck_r6.py (development evidence of the
                 round), finalize_r6.py, run_r6.sh and r6_verify.py (sixth look on every benchmark),
                 devreal.py (development and validation streams with real drift, rebuilt from two files of
                 wing-beat recordings), r7_cmp.py (seventh look: the rejected variant DECK-r7 of
                 deck/var_r7d.py),
                 run_r8.sh and r8_realdep.py (real drift under serial dependence: the benches pamap
                 and dalia, scored once),
                 reproduce.sh (all steps in order)
figures/         figure scripts (matplotlib)
third_party/     DriftLens 0.1.4 source, unmodified (MIT), see PROVENANCE.txt
tests/           tests of the baselines and of the GPU kernels
```

## Reproducing the paper

```
PY=python W=8 bash experiments/reproduce.sh
```

`reproduce.sh` generates the streams and runs the three tuning stages of the baselines (32 held-out, 48
development and 14 native-order development realizations), the per-regime tuning of DECK on the same
realizations, the test campaigns, the timer diagnosis, the confirmation benchmark, the ablations and the
design checks, the sixth design round and writes every table and figure. Every step is resumable. The paper
discloses seven looks at the semi-synthetic, real and AR(1) test streams during the revision. Every detector
ran once on the confirmation benchmark; the sixth look changes regime 2 alone, no confirmation stream falls in
that regime, and `experiments/r6_verify.py` checks that every stream outside regime 2 keeps its alarms.
The seventh look scored a variant with a further screen in regime 0 on every
benchmark, the confirmation benchmark included. A rule written before the run
rejected the variant, so DECK is the design of the sixth look and no reported number changed. The records of
the variant are the `*_r7.jsonl` files in `results/raw`. The development streams of that round
(`experiments/devreal.py`) reorder wing-beat recordings that no test benchmark uses.
A further benchmark with real drift under serial dependence was added after the seven looks
(`experiments/run_r8.sh`): one stream per subject of PAMAP2 (eight streams, 27 inertial channels at 100 Hz)
and of PPG-DaLiA (15 streams, wrist accelerometer at 32 Hz) in recorded order, with the switches between
scripted activities as documented change points. The rules were written
before any data were loaded, every detector kept its frozen configuration and ran once, and no detector
receives the activity labels, so ADWIN, HDDM-A and HDDM-W are absent. The loaders are
`deck/data_pamap2.py` and `deck/data_dalia.py` (the PPG-DaLiA pickles are read through a restricted
unpickler), the records are `results/raw/pamap__tuned.jsonl` and `results/raw/dalia__tuned.jsonl`, and
`experiments/r8_realdep.py` writes `results/summary_realdep.json`. The first pass lost the KSWIN jobs to a
missing river installation; they were rerun with the frozen configuration, and the failed records stay in
the record files and are ignored by the analysis.
`results/raw/archive_stage1` and the `*_r2.jsonl` and `*_r3.jsonl` record files keep the records of the earlier
looks, and `make_tables.py looks` summarizes them.

The paper compares DECK with 17 detectors: 13 main baselines (10 label-free and three label-based) and four
further label-based detectors. The record files, `deck/baselines_kernel.py` and several run scripts also hold
`FoMED-TKDE`, a superseded detector that the paper does not report. `make_tables.py` leaves it out of every
table, rank and test. `experiments/r8_realdep.py` and `results/summary_realdep.json` keep the wearable
benchmark as it was scored, with that detector among 11 label-free baselines. Leaving it out changes no
reported conclusion.

Data (not included; the default folders are `data/...` under `code/`): the USP DS repository (Souza et al., 2020); set `DECK_DATA_ROOT` to the
folder that contains `New datasets/` and `Old datasets/`. Two development sources are wing-beat recordings of the same
repository; their files are found by the end of their names (`incremental_balanced.csv` and
`incremental_imbalanced.csv`). The confirmation benchmark uses eight datasets
of the UCR archive (Dau et al., 2019: ElectricDevices, Crop, FordA, Wafer, ECG5000, TwoPatterns,
ChlorineConcentration, NonInvasiveFetalECGThorax1); set `DECK_UCR_ROOT` to the folder that holds their
`<name>_TRAIN.txt` and `<name>_TEST.txt` files. The wearable benchmark uses PAMAP2 (Reiss and Stricker,
2012; UCI repository id 231) and PPG-DaLiA (Reiss et al., 2019; UCI repository id 495), both CC BY 4.0; set
`DECK_REALDRIFT_ROOT` to the folder that holds `PAMAP2/PAMAP2_Dataset/Protocol/` and
`PPG_DaLiA/extracted/PPG_FieldStudy/`. Every run writes its raw alarm indices to
`results/raw/<bench>__<mode>.jsonl`, so all metrics can be recomputed without rerunning the detectors.

Environment: Python 3.12, torch 2.11 with CUDA 12.8, numpy, scipy, pandas, scikit-learn, river 0.27.0;
chronos-forecasting for the encoder study. The label-based detectors need river; when it lives in a
second environment, pass that interpreter as `PYR` to `reproduce.sh`. Results were produced on an NVIDIA GeForce RTX 5060 Ti (16 GB);
every result record stores the device name and the torch and CUDA versions.

## License

MIT, except for third-party code. `deck/baselines_recent.py` ports QuantTree and QT-EWMA from the authors'
repository, whose licence is NonCommercial-ShareAlike (Politecnico di Milano); that port is for
non-commercial research use. DriftLens in `third_party/driftlens` keeps its MIT licence.
