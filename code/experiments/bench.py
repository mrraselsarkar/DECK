"""Benchmark runner (resumable, parallel).

Usage
-----
python experiments/bench.py gen                       # build semi-synthetic streams (cache)
python experiments/bench.py run --bench heldout --mode grid      # tuning runs
python experiments/bench.py tune                      # pick configs -> results/tuned.json
python experiments/bench.py run --bench usp --mode tuned
python experiments/bench.py run --bench usp --mode default
python experiments/bench.py run --bench ar --mode tuned

Every job appends one JSON line (raw alarm indices included) to
results/raw/<bench>__<mode>.jsonl; finished jobs are skipped on restart.
"""
from __future__ import annotations

import argparse
import hashlib
import zlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
RES = os.path.join(os.path.dirname(CODE), "results")
RAW = os.path.join(RES, "raw")
os.makedirs(RAW, exist_ok=True)

from deck import streams as S  # noqa: E402
from deck.synthetic import ar_multi_drift  # noqa: E402

SS_DIR = os.path.join(S.CACHE, "ss")
KINDS = ["prior", "mean", "cov", "gradual"]
PSIS = [0.0, 0.9]
USP_SEEDS = [0, 1, 2]
HELDOUT_SEEDS = [100, 101]
REAL_SEEDS = [0, 1, 2]
NATIVE_SEEDS = [0, 1, 2]
NATIVE_SPACING = 4000      # mean spacing of the native streams; the gaps are random (below)
# Change points at random spacing (first change, then i.i.d. uniform gaps).  With a fixed
# spacing a data-blind alarm clock of the right period scored F1 = 1 on the held-out streams.
USP_FIRST, USP_GAP = (3000, 4000), (2000, 4000)
NATIVE_FIRST, NATIVE_GAP = (4000, 5000), (3000, 5000)
AR_FIRST, AR_GAP = (4000, 5000), (3000, 5000)
PHIS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
AR_SEEDS = list(range(10))
AR_DEV_SEEDS = [50, 51, 52, 53, 54]   # development AR(1) streams for design checks, never reported as tests
AR_T, AR_D = 20000, 20
AR_MAG = {"mean": 1.5, "cov": 2.0, "null": 0.0}
TOL = {"usp": 1500, "heldout": 1500, "ar": 2000, "native": 2000, "enc": 1500, "dev2": 1500,
       "devnat": 2000, "ardev": 2000, "conf": 1500, "devwide": 1500, "devnatwide": 2000, "dev3": 1500,
       "devreal": 2000, "devrealv": 2000, "pamap": 2000, "dalia": 2000}
# Real drift under serial dependence (rules fixed in results/r8_realdep_rule.md before any data was loaded):
#   pamap : PAMAP2 protocol recordings, 100 Hz, 27 inertial channels (deck/data_pamap2.py)
#   dalia : PPG-DaLiA wrist accelerometer, 32 Hz, 3 channels (deck/data_dalia.py)
# One stream per subject in recorded order; the documented change points are the switches between the
# scripted activities.  The activity labels define the change points, so no detector receives them.
REALDEP = {"pamap": "deck.data_pamap2", "dalia": "deck.data_dalia"}
# Wide-spacing streams.  With gaps uniform on 2,000 to 4,000 a data-blind timer reaches F1 = 0.65,
# and a windowed detector with a loose level can lock its restart cycle onto the changes.  Gaps
# uniform on 2,000 to 12,000 cap the best timer at F1 = 0.35 (scratch calculation clock_ceiling.py).
#   conf    : confirmation benchmark on the eight UCR datasets of deck.streams.UCR_CONF, scored once
#             with every detector frozen; no tuning stage or design check reads it
#   devwide : the same construction on the held-out and development datasets (design checks alone)
WIDE_FIRST, WIDE_GAP, WIDE_T = (3000, 4000), (2000, 12000), 60000
CONF_SEEDS = [0]   # one realization per condition: 64 streams, fixed before the run
DEVWIDE_SEED = 400
DEV2_SEED = 200     # second tuning stage: development streams of experiments/dev.py, one seed
CHRONOS = ["tiny", "mini", "small", "base"]
ENC_STREAMS = [s for s in S.USP_MAIN if s != "Posture"]
ENC_SEEDS = [0, 1, 2]
ENC_DETS = ["DECK@raw", "DECK@pca32", "DECK@rp64"] + [f"DECK@{c}" for c in CHRONOS]

UNSUP = ["DECK", "Raw-MMD", "WB-MMD", "Scan-B", "NEWMA", "CTM", "FoMED-TKDE",
         "KSWIN", "DriftLens", "QT-EWMA", "QuantTree", "EI-kMeans"]
SUP = ["DDM", "EDDM", "ADWIN", "HDDM-A", "HDDM-W", "PH", "STEPD"]
ALL = UNSUP + SUP
# detectors with a run-length parameter: in "default" mode all run at the same target
ARL_DETS = ["DECK", "DECK3", "DECK-r7", "DECK-v5", "DECK-v3", "DECK-u1", "DECK-v2", "DECK-nostats", "DECK-2reg", "Raw-MMD", "WB-MMD", "Scan-B", "NEWMA", "CTM", "DECK-iid", "DECK-pw",
            "DECK-1k", "DECK-quad", "DECK-noquad", "DECK-single", "DECK-switch", "DECK-v1", "DECK-one",
            "QT-EWMA", "QuantTree", "EI-kMeans"]
DEFAULT_A = 20000.0
# option v0 of the seventh-look candidate (frozen: results/devloop/r7d_cfgs/e1.json)
R7_V0 = {"veto": "ar", "vp": 0, "vn": 800, "vm": 400, "vstep": 0.25, "vq": 0.85, "vk": 3.0, "vk0": 8,
         "vback": 1.0, "act_L": 1700, "act_K": 0, "vk_a": 1.5}


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------
def _no_stats(p):
    """Copy of a DECK configuration without the whitened statistics in any regime."""
    q = dict(p, stats="")
    for k in ("dep", "ld"):
        if isinstance(q.get(k), dict):
            q[k] = dict(q[k], stats="")
    return q


def build(name: str, params: dict):
    p = dict(params)
    # DECK is the three-regime detector of deck/var_v3.py (class DECK3, selected in round 3 of the
    # redesign).  DECK-v2 is the two-regime detector of deck/core.py that the paper reports as the
    # previous design; DECK-v1 is the detector of the first submission.  The ablations change one
    # component of DECK at a time.
    if name.startswith("DECK@"):
        from deck.var_v3 import DECK3
        enc = name.split("@")[1]
        e = {"raw": None, "pca32": "pca:32", "rp64": "rp:64"}.get(enc)  # Chronos: X is the embedding
        return DECK3(encoder=e, name=name, **p)
    if name.startswith("DECK-v2@"):
        from deck.core import DECK
        enc = name.split("@")[1]
        e = {"raw": None, "pca32": "pca:32", "rp64": "rp:64"}.get(enc)
        return DECK(encoder=e, name=name, **p)
    if name == "Clock":
        from deck.base import Clock
        return Clock(**p)
    if name in ("DECK", "DECK3"):
        from deck.var_v3 import DECK3
        return DECK3(**p)
    if name == "DECK-v3":
        # the configuration of the fourth test look: target 2,000 in the dependent regimes, which puts
        # the level at its cap of 0.5 there, and a used part of one gap length (own entry in tuned.json)
        from deck.var_v3 import DECK3
        return DECK3(**{**p, "name": "DECK-v3"})
    if name == "DECK-v5":
        # the configuration of the fifth test look: the final detector without the relevance screen of
        # the unresolved regime (own entry in tuned.json)
        from deck.var_v3 import DECK3
        return DECK3(**{**p, "name": "DECK-v5"})
    if name == "DECK-r7":
        # candidate of the seventh test look (results/r7_look7_rule.md): DECK plus the timing-activated
        # relevance screen in regime 0 (deck/var_r7d.py); the configuration of DECK is inherited
        from deck.var_r7d import DECK7d
        return DECK7d(**{**p, "v0": dict(R7_V0), "name": "DECK-r7"})
    if name == "DECK-u1":
        # ablation: used part of one gap length (half of every block dropped) at the level of DECK
        from deck.var_v3 import DECK3
        return DECK3(**{**p, "r_used": 1.0, "name": "DECK-u1"})
    if name == "DECK-v2":
        from deck.core import DECK
        return DECK(**{**p, "name": "DECK-v2"})
    if name == "DECK-nostats":
        # ablation: no whitened statistics in any regime (the Gaussian kernels on scaled features alone)
        from deck.var_v3 import DECK3
        return DECK3(**{**_no_stats(p), "name": "DECK-nostats"})
    if name == "DECK-2reg":
        # ablation: two regimes; streams with an unresolved correlogram use the configuration of regime 1
        from deck.var_v3 import DECK3
        return DECK3(**{**p, "ld": None, "name": "DECK-2reg"})
    if name == "DECK-single":
        # ablation: one rejection raises an alarm in every regime (no dependence-switched run rule)
        from deck.var_v3 import DECK3
        q = dict(p, run_rule=1)
        for k in ("dep", "ld"):
            if isinstance(q.get(k), dict):
                q[k] = dict(q[k], run_rule=1)
        return DECK3(**{**q, "name": "DECK-single"})
    if name == "DECK-iid":
        # ablation: single-sample permutations (b = 1, no gap); the regime still follows the gap rule
        from deck.var_v3 import DECK3
        return DECK3(block=1, name="DECK-iid", **p)
    if name == "DECK-pw":
        # ablation: Politis-White block length without a guard gap
        from deck.var_v3 import DECK3
        return DECK3(block="pw", name="DECK-pw", **p)
    if name == "DECK-1k":
        # ablation: one Gaussian kernel at the median bandwidth and no whitened statistics
        from deck.var_v3 import DECK3
        return DECK3(bw_mults=(1.0,), **{**_no_stats(p), "name": "DECK-1k"})
    if name == "DECK-one":
        # earlier ablation of DECK-v2: one configuration for every stream
        from deck.core import DECK
        return DECK(**{**p, "name": "DECK-one"})
    if name == "DECK-switch":
        from deck.core import DECK
        return DECK(**{**p, "run_rule": 0, "name": "DECK-switch"})
    if name == "DECK-v1":
        # the detector of the first submission: single-window rule and burn-in = n0
        from deck.core import DECK
        p.setdefault("burnin", int(p.get("n0", 300)))
        return DECK(run_rule=1, pooled=False, name="DECK-v1", **p)
    if name == "DECK-quad":
        from deck.core import DECK
        return DECK(quad=True, name="DECK-quad", **p)
    if name == "DECK-noquad":
        from deck.core import DECK
        return DECK(quad=False, name="DECK-noquad", **p)
    if name == "Raw-MMD":
        from deck.core import make_raw_mmd
        return make_raw_mmd(**p)
    if name == "WB-MMD":
        from deck.baselines_kernel import WildBootstrapMMD
        return WildBootstrapMMD(**p)
    if name == "CTM":
        from deck.baselines_kernel import ConformalMartingale
        return ConformalMartingale(**p)
    if name == "FoMED-TKDE":
        from deck.baselines_kernel import FoMEDTKDE
        return FoMEDTKDE(**p)
    if name == "Scan-B":
        from deck.baselines_online import ScanB
        return ScanB(**p)
    if name == "NEWMA":
        from deck.baselines_online import NEWMA
        return NEWMA(**p)
    if name == "QT-EWMA":
        from deck.baselines_recent import QTEWMA
        return QTEWMA(**p)
    if name == "QuantTree":
        from deck.baselines_recent import QuantTreeCD
        return QuantTreeCD(**p)
    if name == "EI-kMeans":
        from deck.baselines_recent import EIkMeans
        return EIkMeans(**p)
    from deck import baselines_classic as BC
    return BC.build(name, **p)


def grid(name: str):
    """Tuning grids (searched on the held-out streams UWave and Yoga)."""
    A3 = [5000.0, 20000.0, 100000.0]
    W3 = [(300, 60), (600, 120), (1200, 240), (2400, 480)]
    # Balanced window pairs of DECK (reference-to-window ratio 1)
    WBAL = [(600, 600), (1000, 500), (1000, 1000), (1200, 600), (1200, 1200), (1500, 1000), (800, 400), (1000, 400)]
    # Every grid below was extended beyond each edge at which its held-out optimum lay
    # (the first block of each list is the original grid, so its runs are reused).  After the change
    # to random change times the retuned optima were checked again and every edge optimum got one
    # more step ("ext2" blocks), except at a bound of the parameter's domain: the per-test level of
    # WB-MMD reaches its cap 0.5 at A = 2,000, and a reference set of QT-EWMA or EI-kMeans cannot
    # exceed the 3,000 samples before the earliest first change.  A third round ("ext3") continued every
    # grid whose optimum still lay on an edge, unless the last step had raised the held-out F1 by less
    # than 0.01 (Raw-MMD, EDDM and FoMED-TKDE stopped there).  Rounds continue ("ext4", ...) under the
    # same rule until no grid qualifies.
    if name == "Clock":
        # data-blind reference: an alarm every P samples, whatever the data
        return [{"period": P} for P in [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 5000, 6000]]
    if name == "DECK-v1":
        return [{"arl0": a, "n0": n0, "m0": m0} for a in A3 for n0, m0 in W3]
    if name == "Raw-MMD":
        # Raw-MMD shares the window grid of DECK; A extended beyond 100,000 and below 5,000
        return ([{"arl0": a, "n0": n0, "m0": m0} for a in A3 for n0, m0 in W3]
                + [{"arl0": a, "n0": n0, "m0": m0} for a in [2000.0, 500000.0] for n0, m0 in W3]
                + [{"arl0": a, "n0": n0, "m0": m0, "ref_cur_ratio": 1}
                   for a in [2000.0] + A3 + [500000.0] for n0, m0 in WBAL]
                # ext2: A = 2,500,000
                + [{"arl0": 2.5e6, "n0": n0, "m0": m0} for n0, m0 in W3]
                + [{"arl0": 2.5e6, "n0": n0, "m0": m0, "ref_cur_ratio": 1} for n0, m0 in WBAL])
    if name == "DECK":
        # reference-to-window ratio 5 (W3) and balanced windows (ratio 1); alarm rule r:
        # the dependence switch (run_rule 0, default) or one rejection (run_rule 1).
        # Balanced windows and the target A were extended until the held-out optimum was
        # interior (as for QuantTree); the switch needs A > n + 2m, so A = 2000 is r = 1 alone.
        WB = [(600, 600), (1000, 500), (1000, 1000), (1200, 600), (1200, 1200), (1500, 1000)]
        WB2 = [(800, 400), (1000, 400)]
        sw = ([{"arl0": a, "n0": n0, "m0": m0} for a in A3 for n0, m0 in W3]
              + [{"arl0": a, "n0": n0, "m0": m0, "ref_cur_ratio": 1} for a in A3 for n0, m0 in WB + WB2])
        one = ([{"arl0": a, "n0": n0, "m0": m0, "run_rule": 1} for a in [2000.0] + A3 for n0, m0 in W3]
               + [{"arl0": a, "n0": n0, "m0": m0, "ref_cur_ratio": 1, "run_rule": 1}
                  for a in [2000.0] + A3 for n0, m0 in WB + WB2])
        # ext2: the switch at A = 2,000 for the window pairs with n0 + 2 m0 < 2,000
        sw2 = ([{"arl0": 2000.0, "n0": n0, "m0": m0} for n0, m0 in W3 if n0 + 2 * m0 < 2000]
               + [{"arl0": 2000.0, "n0": n0, "m0": m0, "ref_cur_ratio": 1}
                  for n0, m0 in WB + WB2 if n0 + 2 * m0 < 2000])
        # ext6: DECK is tuned per burn-in branch (analyze.tune_branches).  The optimum of the
        # dependent branch, (n0, m0) = (1000, 400) at A = 2,000, lay at the smallest balanced m0,
        # so balanced pairs with m0 = 300 extend that edge (A = 2,000 is the domain bound: the
        # level reaches its cap 0.5).
        ext6 = [{"arl0": a, "n0": n0, "m0": m0, "ref_cur_ratio": 1, "run_rule": 1}
                for a in [2000.0, 5000.0] for n0, m0 in [(600, 300), (800, 300), (1000, 300), (1200, 300)]]
        return sw + one + sw2 + ext6
    if name == "WB-MMD":
        return ([{"arl0": a, "n0": n0, "m0": m0, "l": l} for a in A3 for n0, m0 in W3
                 for l in ["auto", 20]]
                + [{"arl0": 500000.0, "n0": n0, "m0": m0, "l": l} for n0, m0 in W3 for l in ["auto", 20]]
                + [{"arl0": a, "n0": n0, "m0": m0, "l": "auto"}
                   for a in [2000.0] + A3 + [500000.0] for n0, m0 in WBAL])
    if name == "Scan-B":
        return ([{"B0": b, "arl0": a, "burnin": max(300, 5 * b)} for b in [30, 50, 100, 200] for a in A3]
                # ext2: B0 = 400 and A = 500,000
                + [{"B0": 400, "arl0": a, "burnin": 2000} for a in A3 + [500000.0]]
                + [{"B0": b, "arl0": 500000.0, "burnin": max(300, 5 * b)} for b in [30, 50, 100, 200]]
                # ext3: B0 = 600 (burn-in 3,000, the domain bound) and A = 2,500,000
                + [{"B0": 600, "arl0": a, "burnin": 3000} for a in A3 + [500000.0, 2.5e6]]
                + [{"B0": b, "arl0": 2.5e6, "burnin": max(300, 5 * b)} for b in [30, 50, 100, 200, 400]]
                # ext4: A = 12,500,000
                + [{"B0": b, "arl0": 1.25e7, "burnin": max(300, 5 * b)} for b in [30, 50, 100, 200, 400, 600]]
                # ext7: A = 62,500,000 (the step 2.5e6 -> 1.25e7 gained 0.012 in F1 over the 80 tuning runs)
                + [{"B0": b, "arl0": 6.25e7, "burnin": max(300, 5 * b)} for b in [30, 50, 100, 200, 400, 600]])
    if name == "NEWMA":
        return ([{"B": b, "arl0": a} for b in [30, 50, 100] for a in [5000.0, 1e5, 1e7]]
                + [{"B": 200, "arl0": a, "burnin": 600} for a in [5000.0, 1e5, 1e7]]  # ext2: B = 200 (burn-in > 2B)
                # ext4: B = 400 and A = 2,000
                + [{"B": 400, "arl0": a, "burnin": 1000} for a in [2000.0, 5000.0, 1e5, 1e7]]
                + [{"B": b, "arl0": 2000.0} for b in [30, 50, 100]]
                + [{"B": 200, "arl0": 2000.0, "burnin": 600}]
                # ext5: B = 800
                + [{"B": 800, "arl0": a, "burnin": 2000} for a in [2000.0, 5000.0, 1e5, 1e7]])
    if name == "CTM":
        return [{"arl0": a, "betting": bt} for a in A3 + [500000.0] for bt in ["plugin", "jumper"]]
    if name == "FoMED-TKDE":
        return ([{"block": b, "alpha": a} for b in [None, 5, 10, 20] for a in [0.05, 0.01, 0.001]]
                + [{"block": b, "alpha": 0.0001} for b in [None, 5, 10, 20]])  # ext2: alpha = 1e-4
    if name == "QT-EWMA":
        return ([{"arl0": a, "K": 32, "N": N, "lam": lam} for a in A3 for N in [500, 1000, 2000]
                 for lam in [0.005, 0.01, 0.03, 0.1]]
                # ext2: N = 3,000 (the domain bound: the earliest first change is at 3,000)
                + [{"arl0": a, "K": 32, "N": 3000, "lam": lam} for a in A3
                   for lam in [0.005, 0.01, 0.03, 0.1]])
    if name == "QuantTree":
        # extended until the held-out optimum was interior (batch size and target A)
        return [{"arl0": a, "K": 32, "N": N, "nu": nu} for a in [2000.0] + A3 for N in [500, 1000, 2000]
                for nu in [32, 64, 128, 256, 512, 1024, 2048]]
    if name == "EI-kMeans":
        return ([{"arl0": a, "N": N, "W": W} for a in A3 for N in [500, 1000, 2000]
                 for W in [100, 200, 400, 800, 1600]]
                # ext2: N = 3,000 (domain bound, as for QT-EWMA) and A = 500,000
                + [{"arl0": a, "N": 3000, "W": W} for a in A3 for W in [100, 200, 400, 800, 1600]]
                + [{"arl0": 500000.0, "N": N, "W": W} for N in [500, 1000, 2000, 3000]
                   for W in [100, 200, 400, 800, 1600]])
    from deck import baselines_classic as BC
    return BC.grid(name)


def cfg_id(params: dict) -> str:
    s = json.dumps(params, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# streams
# ---------------------------------------------------------------------------
def ss_path(name, kind, psi, seed):
    return os.path.join(SS_DIR, f"{name}_{kind}_{psi:.2f}_{seed}.npz")


def gen_one(args):
    name, kind, psi, seed = args
    p = ss_path(name, kind, psi, seed)
    if os.path.exists(p):
        return p
    X, y = S.load_usp(name)
    T = S.stream_length(len(X))
    st = S.make_semisynthetic(X, y, T, kind, psi, seed=1000 * seed + zlib.crc32(name.encode()) % 997,
                              gap_range=USP_GAP, first_range=USP_FIRST,
                              pos_seed=[seed, zlib.crc32(name.encode()) % 9973, zlib.crc32(kind.encode()) % 997,
                                        int(round(100 * psi)), 2027])
    np.savez(p, X=st.X, y=st.y, drifts=np.asarray(st.drifts), kinds=np.asarray(st.kinds))
    return p


def wide_path(bench, name, kind, psi, seed):
    return os.path.join(SS_DIR, f"{bench}_{name}_{kind}_{psi:.2f}_{seed}.npz")


def gen_wide(bench, spec):
    """Wide-spacing stream of WIDE_T samples (benches "conf" and "devwide"), built on first use."""
    name, kind, psi, seed = spec["stream"], spec["kind"], spec["psi"], int(spec["seed"])
    p = wide_path(bench, name, kind, psi, seed)
    if os.path.exists(p):
        return p
    os.makedirs(SS_DIR, exist_ok=True)
    if bench == "conf":
        X, y = S.load_ucr(name)
    elif name in S.USP_HELDOUT:
        X, y = S.load_usp(name)
    else:
        from experiments import dev as V
        X, y = V.load_dev(name)
    h = zlib.crc32(name.encode())
    st = S.make_semisynthetic(X, y, WIDE_T, kind, psi, seed=5000 + 1000 * seed + h % 997,
                              gap_range=WIDE_GAP, first_range=WIDE_FIRST,
                              pos_seed=[seed, h % 9973, zlib.crc32(kind.encode()) % 997,
                                        int(round(100 * psi)), 2031])
    tmp = p[:-4] + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, X=st.X, y=st.y, drifts=np.asarray(st.drifts), kinds=np.asarray(st.kinds))
    try:
        os.replace(tmp, p)
    except OSError:
        # another worker built the same stream first (the content is deterministic) and holds it open
        if not os.path.exists(p):
            raise
        try:
            os.remove(tmp)
        except OSError:
            pass
    return p


def stream_specs(bench):
    if bench in ("conf", "devwide"):
        if bench == "conf":
            names, seeds = S.UCR_CONF, CONF_SEEDS
        else:
            from experiments import dev as V
            names, seeds = S.USP_HELDOUT + V.DEV, [DEVWIDE_SEED]
        return [dict(stream=n, kind=k, psi=psi, seed=s)
                for n in names for k in KINDS for psi in PSIS for s in seeds]
    if bench == "dev2":
        from experiments import dev as V
        return [s for s in V.specs("dev") if s["seed"] == DEV2_SEED]
    if bench == "dev3":     # the second seed of the same development streams (design checks of round 6)
        from experiments import dev as V
        return [s for s in V.specs("dev") if s["seed"] != DEV2_SEED]
    if bench == "enc":
        return [dict(stream=n, kind=k, psi=psi, seed=s)
                for n in ENC_STREAMS for k in KINDS for psi in PSIS for s in ENC_SEEDS]
    if bench in ("usp", "heldout"):
        names = S.USP_MAIN if bench == "usp" else S.USP_HELDOUT
        seeds = USP_SEEDS if bench == "usp" else HELDOUT_SEEDS
        return [dict(stream=n, kind=k, psi=psi, seed=s)
                for n in names for k in KINDS for psi in PSIS for s in seeds]
    if bench == "native":
        return [dict(stream=n, kind="native", psi=None, seed=s)
                for n in S.NATIVE for s in NATIVE_SEEDS]
    if bench in ("devnat", "devnatwide"):
        from experiments import dev as V
        return V.specs(bench)
    if bench in ("devreal", "devrealv"):  # real-drift development streams rebuilt from two wing-beat recording files
        from experiments import devreal as DR
        return DR.specs(bench)
    if bench in REALDEP:
        import importlib
        M = importlib.import_module(REALDEP[bench])
        return [dict(stream=n, kind="real", psi=None, seed=s) for n in M.eligible() for s in REAL_SEEDS]
    if bench in ("ar", "ardev"):
        seeds = AR_SEEDS if bench == "ar" else AR_DEV_SEEDS
        return [dict(stream=f"AR{phi}", kind=k, psi=phi, seed=s)
                for phi in PHIS for k in ["null", "mean", "cov"] for s in seeds]
    raise ValueError(bench)


def load_stream(bench, spec):
    if bench in ("conf", "devwide"):
        z = np.load(gen_wide(bench, spec))
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    if bench in ("dev2", "dev3"):
        from experiments import dev as V
        V.gen_one((spec["stream"], spec["kind"], spec["psi"], spec["seed"]))
        return V.load("dev", spec)
    if bench in ("usp", "heldout", "enc"):
        z = np.load(ss_path(spec["stream"], spec["kind"], spec["psi"], spec["seed"]))
        return z["X"], z["y"], [int(v) for v in z["drifts"]]
    if bench == "native":
        X, y = S.load_native(spec["stream"])
        Xd, drifts, _ = S.inject_native(X, NATIVE_SPACING, seed=500 + spec["seed"],
                                        gap_range=NATIVE_GAP, first_range=NATIVE_FIRST,
                                        pos_seed=[spec["seed"], zlib.crc32(spec["stream"].encode()) % 9973, 2027])
        return Xd, y, drifts
    if bench in ("devnat", "devnatwide"):
        from experiments import dev as V
        return V.load(bench, spec)
    if bench in ("devreal", "devrealv"):
        from experiments import devreal as DR
        return DR.load(spec)
    if bench in REALDEP:
        import importlib
        X, _, d = importlib.import_module(REALDEP[bench]).load(spec["stream"])
        return X, None, d   # y = None: the activity labels define the change points
    if bench in ("ar", "ardev"):
        phi, kind, seed = spec["psi"], spec["kind"], spec["seed"]
        rng = np.random.default_rng(7000 + 100 * seed + int(phi * 100) + {"null": 0, "mean": 1, "cov": 2}[kind] * 13)
        # the change points depend on the seed alone, so they are shared across phi and kind
        drifts = [] if kind == "null" else S.random_change_points(
            AR_T, np.random.default_rng([8000 + int(seed), 2027]), AR_FIRST, AR_GAP, end_margin=2000)
        X = ar_multi_drift(AR_T, AR_D, phi, kind, drifts, AR_MAG[kind], rng)
        return X.astype(np.float32), None, drifts
    raise ValueError(bench)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------
def job(args):
    bench, spec, det, params = args
    out = dict(bench=bench, det=det, cfg=cfg_id(params), params=params, **spec)
    try:
        X, y, drifts = load_stream(bench, spec)
        if bench == "enc" and det.split("@")[-1] in CHRONOS:
            X = np.load(os.path.join(S.CACHE, "emb", det.split("@")[1],
                                     f"{spec['stream']}_{spec['kind']}_{spec['psi']:.2f}_{spec['seed']}.npy"))
        d = build(det, params)
        if getattr(d, "supervised", False) and y is None:
            out["skipped"] = "no labels"
            return out
        t0 = time.perf_counter()
        alarms = d.run(X, y if getattr(d, "supervised", False) or det == "DriftLens" else None,
                       seed=int(spec["seed"]))
        out["runtime"] = time.perf_counter() - t0
        if getattr(d, "uses_gpu", False):
            from deck.gpu import run_info
            out.update(run_info())
        else:
            out["device"] = "cpu"
        out["T"] = int(len(X))
        out["drifts"] = [int(v) for v in drifts]
        out["tol"] = TOL[bench]
        out["alarms"] = [int(a) for a in np.asarray(alarms)]
        for attr in ("b_", "gap_", "n_", "m_", "alpha_", "b_hat_", "r_", "branch_", "L_"):
            if hasattr(d, attr):
                v = getattr(d, attr)
                out[attr.rstrip("_")] = float(v) if v is not None else None
        prof = getattr(d, "profile_", None)
        if isinstance(prof, dict):
            out["q_hat"] = float(prof.get("m_hat", float("nan")))
            out["theta_hat"] = float(prof.get("tau", float("nan")))
    except Exception as e:  # keep the campaign running, record the error
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-1500:]
    return out


def key_of(r):
    return (r["det"], r["cfg"], r["stream"], r["kind"], str(r["psi"]), int(r["seed"]))


def tuned_params(det: str, tuned: dict) -> dict:
    """Held-out configuration of a detector; DECK ablations and encoders inherit DECK's."""
    if det.startswith("DECK-v2@"):
        return dict(tuned["DECK-v2"])
    base = "DECK" if (det.startswith("DECK-") or det.startswith("DECK@")) else det
    p = dict(tuned.get(det, tuned.get(base, {})))
    if isinstance(p.get("dep"), dict):
        p["dep"] = dict(p["dep"])
    if isinstance(p.get("ld"), dict):
        p["ld"] = dict(p["ld"])
    return p


def common_target_params(det: str, tuned: dict, arl0: float = DEFAULT_A) -> dict:
    """Studies on AR(1) streams ("default" mode, trade-off, sensitivity): every detector keeps
    its held-out configuration, and detectors with a run-length target run at the common A."""
    p = tuned_params(det, tuned)
    if det in ARL_DETS:
        p["arl0"] = float(arl0)
        if isinstance(p.get("dep"), dict):
            p["dep"] = dict(p["dep"], arl0=float(arl0))
        if isinstance(p.get("ld"), dict):
            p["ld"] = dict(p["ld"], arl0=float(arl0))
    return p


def run(bench, mode, dets, workers, tuned_file=None, label=""):
    """tuned_file: configuration file (default results/tuned.json); label: suffix of the record file,
    e.g. 'r2' writes raw/<bench>__<mode>_r2.jsonl (round-2 test campaign, see experiments/r2_seed.py)."""
    path = os.path.join(RAW, f"{bench}__{mode}" + (f"_{label}" if label else "") + ".jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add(key_of(r))
            except json.JSONDecodeError:
                pass
    tuned = {}
    tp = tuned_file or os.path.join(RES, "tuned.json")
    if mode in ("tuned", "default"):
        tuned = json.load(open(tp))
    if mode == "top":
        top = json.load(open(os.path.join(RES, "stage2_configs.json")))
    jobs = []
    for det in dets:
        if mode == "grid":
            plist = grid(det)
        elif mode == "top":
            plist = top.get(det, [])
        elif mode == "tuned":
            plist = [tuned_params(det, tuned)]
        else:
            plist = [common_target_params(det, tuned)]
        for params in plist:
            for spec in stream_specs(bench):
                r = dict(det=det, cfg=cfg_id(params), **spec)
                if key_of(r) in done:
                    continue
                jobs.append((bench, spec, det, params))
    # heavy jobs first for better load balance
    order = {"usp": 1, "heldout": 1, "ar": 2}
    print(f"[{bench}/{mode}] {len(jobs)} jobs to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=20) as pool, open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                print("ERROR", r["det"], r["stream"], r["kind"], r.get("error"), flush=True)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(jobs)} done, {el / 60:.1f} min, eta {el / (i + 1) * (len(jobs) - i - 1) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "run"])
    ap.add_argument("--bench", default="usp")
    ap.add_argument("--mode", default="tuned", choices=["grid", "tuned", "default", "top"])
    ap.add_argument("--dets", default=",".join(ALL))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tuned", default=None, help="configuration file (default results/tuned.json)")
    ap.add_argument("--label", default="", help="suffix of the record file")
    a = ap.parse_args()
    if a.cmd == "gen":
        os.makedirs(SS_DIR, exist_ok=True)
        specs = [(n, k, psi, s) for n in S.USP_MAIN for k in KINDS for psi in PSIS for s in USP_SEEDS]
        specs += [(n, k, psi, s) for n in S.USP_HELDOUT for k in KINDS for psi in PSIS for s in HELDOUT_SEEDS]
        with Pool(a.workers) as pool:
            for i, p in enumerate(pool.imap_unordered(gen_one, specs)):
                if (i + 1) % 20 == 0:
                    print(f"gen {i + 1}/{len(specs)}", flush=True)
        print("gen done")
        return
    run(a.bench, a.mode, a.dets.split(","), a.workers, a.tuned, a.label)


if __name__ == "__main__":
    main()
