"""Generate every LaTeX table of the paper and the supplement from the raw
result files (results/raw/*.jsonl).  Usage: python experiments/make_tables.py
Tables are written to paper/tables/.  Bold marks the best value of a column
(ties all bold); the DECK row is shaded with deckOurs."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.analyze import load, rank_table, RES  # noqa: E402
from experiments import bench as B  # noqa: E402

PAPER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper")
TAB = os.path.join(PAPER, "tables")
os.makedirs(TAB, exist_ok=True)

# the record files also hold FoMED-TKDE, a superseded design; it is not reported, ranked or tested
UNSUP = ["Raw-MMD", "WB-MMD", "Scan-B", "NEWMA", "CTM", "KSWIN", "DriftLens",
         "QT-EWMA", "QuantTree", "EI-kMeans"]
SUP = ["DDM", "EDDM", "ADWIN", "HDDM-A", "HDDM-W", "PH", "STEPD"]
# the main paper cites ADWIN and HDDM; the other four label-based detectors are cited and reported in the
# supplement (Table S-labelbased), which keeps the main reference list within the journal's budget
SUP_MAIN = ["ADWIN", "HDDM-A", "HDDM-W"]
REF = "Clock"  # data-blind reference: shown for scale, never ranked, tested or bolded
SHOW = {"FoMED-TKDE": "FoMED", "DECK-iid": "DECK, $b=1$", "DECK-pw": "DECK, Politis--White block",
        "DECK-1k": "DECK, one kernel", "DECK-single": "DECK, single rule",
        "DECK-2reg": "DECK, two regimes", "DECK-nostats": "DECK, no whitened kernels",
        "DECK-v2": "DECK, look-2 design", "DECK-v1": "DECK, first design",
        "DECK-v3": "DECK, look-4 design", "DECK-u1": "DECK, used part $u=g$",
        "DECK-v5": "DECK, no relevance screen"}


def show(d):
    return SHOW.get(d, d)


def fmt(v, nd=3, bold=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    s = f"{v:.{nd}f}"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_int(v, bold=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    s = f"{v:,.0f}"
    return f"\\textbf{{{s}}}" if bold else s


def is_best(vals, v, higher=True, tol=5e-4):
    vv = [x for x in vals if x is not None and np.isfinite(x)]
    if not vv or v is None or not np.isfinite(v):
        return False
    b = max(vv) if higher else min(vv)
    nd = max(0, int(round(-np.log10(2 * tol))))
    return round(float(v), nd) == round(float(b), nd)


def write(name, body):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write(body)
    print("wrote", name)


# ---------------------------------------------------------------------------
# main comparison (USP semi-synthetic, tuned)
# ---------------------------------------------------------------------------
def ref_summary(df_all, ref=REF):
    """Mean F1, precision, recall, median delay and FA/1k of the data-blind reference;
    it is shown for scale and takes no part in ranks, tests or bold marks."""
    r = df_all[df_all.det == ref]
    if r.empty:
        return None
    return pd.Series({"f1": r.f1.mean(), "f1sd": r.f1.std(), "prec": r.precision.mean(),
                      "rec": r.recall.mean(), "delay": r.median_delay.median(), "fa": r.fa_per_1000.mean()})


def main_table(bench="usp", mode="tuned", name="tab_main.tex", dets_unsup=UNSUP, dets_sup=SUP_MAIN):
    df_all = load(bench, mode)
    clock = ref_summary(df_all)
    df = df_all[df_all.det.isin(["DECK"] + dets_unsup + dets_sup)].copy()
    df["psi"] = df["psi"].astype(float).fillna(-1.0)  # real streams carry no psi
    piv, avg_rank, fr, tests = rank_table(df, "f1", "DECK")
    g = df.groupby("det")
    summ = pd.DataFrame({
        "f1": g.f1.mean(), "f1sd": g.f1.std(), "prec": g.precision.mean(), "rec": g.recall.mean(),
        "delay": g.median_delay.median(), "fa": g.fa_per_1000.mean()})
    summ["rank"] = avg_rank
    cols = {"f1": True, "prec": True, "rec": True, "delay": False, "fa": False, "rank": False}
    best = {c: [summ.loc[d, c] for d in summ.index] for c in cols}
    lines = []

    def row(d, shade=False):
        s = summ.loc[d]
        cells = [show(d)]
        cells.append(fmt(s.f1, 3, is_best(best["f1"], s.f1)) + f"\\,$\\pm$\\,{s.f1sd:.2f}")
        cells.append(fmt(s.prec, 3, is_best(best["prec"], s.prec)))
        cells.append(fmt(s.rec, 3, is_best(best["rec"], s.rec)))
        cells.append(fmt_int(s.delay, is_best(best["delay"], s.delay, False, 0.5)))
        cells.append(fmt(s.fa, 3, is_best(best["fa"], s.fa, False)))
        cells.append(fmt(s["rank"], 2, is_best(best["rank"], s["rank"], False, 5e-3)))
        if d == "DECK":
            cells += ["--", "--"]
        else:
            t = tests.get(d)
            cells.append(f"{t['wins']}/{t['ties']}/{t['losses']}" if t else "--")
            p = t["p_holm"] if t else np.nan
            cells.append("$<$0.001" if p < 1e-3 else f"{p:.3f}")
        pre = "\\rowcolor{deckOurs}" if shade else ""
        return pre + " & ".join(cells) + " \\\\"

    lines.append("\\multicolumn{9}{@{}l}{\\emph{Label-free detectors}}\\\\")
    for d in sorted([x for x in dets_unsup if x in summ.index], key=lambda x: summ.loc[x, "rank"]):
        lines.append(row(d))
    lines.append("\\midrule")
    lines.append("\\multicolumn{9}{@{}l}{\\emph{Label-based detectors (labels of every sample)}}\\\\")
    for d in sorted([x for x in dets_sup if x in summ.index], key=lambda x: summ.loc[x, "rank"]):
        lines.append(row(d))
    if clock is not None:
        lines.append("\\midrule")
        lines.append("\\multicolumn{9}{@{}l}{\\emph{Data-blind reference (an alarm every $P$ samples)}}\\\\")
        lines.append(" & ".join([show(REF), fmt(clock.f1, 3) + f"\\,$\\pm$\\,{clock.f1sd:.2f}", fmt(clock.prec, 3),
                                 fmt(clock.rec, 3), fmt_int(clock.delay), fmt(clock.fa, 3), "--", "--", "--"]) + " \\\\")
    lines.append("\\midrule")
    lines.append(row("DECK", True))
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c>{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c@{}}\n"
            "\\toprule\n"
            "& \\multicolumn{3}{>{\\columncolor{deckAHead}}c}{Detection} & \\multicolumn{2}{>{\\columncolor{deckBHead}}c}{Delay and false alarms} & "
            "\\multicolumn{3}{>{\\columncolor{deckDHead}}c}{Ranking against DECK}\\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\n"
            "Detector & F1 & Prec. & Rec. & Delay & FA/1k & Rank & W/T/L & $p_{\\mathrm{Holm}}$\\\\\n\\midrule\n")
    body = head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write(name, body)
    meta = dict(n_cond=int(len(piv)), friedman=float(fr.statistic) if fr else None,
                clock=None if clock is None else {k: float(v) for k, v in clock.items()},
                friedman_p=float(fr.pvalue) if fr else None,
                summary=summ.round(4).to_dict(orient="index"),
                tests={k: {kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in v.items()}
                       for k, v in tests.items()})
    json.dump(meta, open(os.path.join(RES, f"summary_{bench}_{mode}.json"), "w"), indent=1)
    return summ, meta


def main2_table(name="tab_main2.tex", benches=("conf", "usp"), dets_unsup=UNSUP, dets_sup=SUP_MAIN):
    """Main-paper table: the confirmation and the semi-synthetic benchmark side by side (F1, median delay,
    false alarms per 1,000, average rank, W/T/L and the Holm-corrected Wilcoxon p-value against DECK).  The
    full tables with precision, recall and the spread are tab_conf.tex and tab_main.tex (supplement).
    Rows are ordered by the average rank on the first benchmark.  CPU part: averaging the loaded records."""
    S = {}
    for b in benches:
        df_all = load(b, "tuned")
        df = df_all[df_all.det.isin(["DECK"] + dets_unsup + dets_sup)]
        piv, avg_rank, fr, tests = rank_table(df, "f1", "DECK")
        g = df.groupby("det")
        summ = pd.DataFrame({"f1": g.f1.mean(), "delay": g.median_delay.median(), "fa": g.fa_per_1000.mean()})
        summ["rank"] = avg_rank
        S[b] = (summ, tests, ref_summary(df_all))
    cols = {"f1": True, "delay": False, "fa": False, "rank": False}

    def cells_of(b, d):
        summ, tests, _ = S[b]
        s = summ.loc[d]
        best = {c: list(summ[c].values) for c in cols}
        out = [fmt(s.f1, 3, is_best(best["f1"], s.f1)), fmt_int(s.delay, is_best(best["delay"], s.delay, False, 0.5)),
               fmt(s.fa, 3, is_best(best["fa"], s.fa, False)), fmt(s["rank"], 2, is_best(best["rank"], s["rank"], False, 5e-3))]
        if d == "DECK":
            return out + ["--", "--"]
        t = tests[d]
        return out + [f"{t['wins']}/{t['ties']}/{t['losses']}", "$<$0.001" if t["p_holm"] < 1e-3 else f"{t['p_holm']:.3f}"]

    def row(d, shade=False):
        return ("\\rowcolor{deckOurs}" if shade else "") + " & ".join([show(d)] + cells_of(benches[0], d)
                                                                      + cells_of(benches[1], d)) + " \\\\"
    first = S[benches[0]][0]
    lines = ["\\multicolumn{13}{@{}l}{\\emph{Label-free detectors}}\\\\"]
    for d in sorted([x for x in dets_unsup if x in first.index], key=lambda x: first.loc[x, "rank"]):
        lines.append(row(d))
    lines += ["\\midrule", "\\multicolumn{13}{@{}l}{\\emph{Label-based detectors (labels of every sample)}}\\\\"]
    for d in sorted([x for x in dets_sup if x in first.index], key=lambda x: first.loc[x, "rank"]):
        lines.append(row(d))
    lines += ["\\midrule", "\\multicolumn{13}{@{}l}{\\emph{Data-blind reference (an alarm every $P$ samples)}}\\\\"]
    ck = [show(REF)]
    for b in benches:
        c = S[b][2]
        ck += [fmt(c.f1, 3), fmt_int(c.delay), fmt(c.fa, 3), "--", "--", "--"]
    lines += [" & ".join(ck) + " \\\\", "\\midrule", row("DECK", True)]
    blk = lambda col: "".join(f">{{\\columncolor{{{col}}}}}c" for _ in range(6))
    head = ("\\begin{tabular}{@{}l" + blk("deckDBody") + blk("deckABody") + "@{}}\n\\toprule\n"
            "& \\multicolumn{6}{>{\\columncolor{deckDHead}}c}{Confirmation streams (64 realizations, scored once)} & "
            "\\multicolumn{6}{>{\\columncolor{deckAHead}}c}{Semi-synthetic streams (192 realizations)}\\\\\n"
            "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
            "Detector & F1 & Delay & FA/1k & Rank & W/T/L & $p_{\\mathrm{Holm}}$ & F1 & Delay & FA/1k & Rank & W/T/L & $p_{\\mathrm{Holm}}$\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
# per-kind F1 (supplement)
# ---------------------------------------------------------------------------
def kind_table(bench="usp", mode="tuned", name="tab_kinds.tex"):
    df = load(bench, mode)
    df = df[df.det.isin(["DECK"] + UNSUP + SUP_MAIN)]
    t = df.groupby(["det", "kind", "psi"]).f1.mean().unstack(["kind", "psi"])
    kinds = ["prior", "mean", "cov", "gradual"]
    cols = [(k, p) for k in kinds for p in [0.0, 0.9]]
    t = t[cols]
    lines = []
    order = sorted([d for d in t.index if d != "DECK"], key=lambda d: -t.loc[d].mean()) + ["DECK"]
    for d in order:
        cells = [show(d)]
        for c in cols:
            v = t.loc[d, c]
            cells.append(fmt(v, 2, is_best(list(t[c].values), v, True, 5e-3)))
        cells.append(fmt(t.loc[d].mean(), 3, is_best(list(t.mean(axis=1).values), t.loc[d].mean())))
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        lines.append(pre + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l" + "cc" * 4 + "c@{}}\n\\toprule\n"
            "& \\multicolumn{2}{c}{Prior} & \\multicolumn{2}{c}{Mean} & \\multicolumn{2}{c}{Covariance} & \\multicolumn{2}{c}{Gradual} & \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
            "Detector & $\\psi{=}0$ & $0.9$ & $0$ & $0.9$ & $0$ & $0.9$ & $0$ & $0.9$ & Mean\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
# AR validity (null false alarms and F1 by phi)
# ---------------------------------------------------------------------------
def ar_table(mode="default", name="tab_ar.tex", dets=None):
    df = load("ar", mode)
    dets = dets or ["DECK"] + [d for d in UNSUP]
    df = df[df.det.isin(dets)]
    phis = sorted(df.psi.unique())
    nul = df[df.kind == "null"].groupby(["det", "psi"]).fa_per_1000.mean().unstack()
    f1 = df[df.kind != "null"].groupby(["det", "psi"]).f1.mean().unstack()
    lines = []
    order = sorted([d for d in dets if d != "DECK" and d in nul.index], key=lambda d: nul.loc[d].mean()) + ["DECK"]
    for d in order:
        cells = [show(d)]
        for p in phis:
            v = nul.loc[d, p]
            cells.append(fmt(v, 2, is_best(list(nul[p].values), v, False, 5e-3)))
        for p in phis:
            v = f1.loc[d, p]
            cells.append(fmt(v, 2, is_best(list(f1[p].values), v, True, 5e-3)))
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        lines.append(pre + " & ".join(cells) + " \\\\")
    k = len(phis)
    ph = " & ".join(f"{p:g}" for p in phis)
    head = ("\\begin{tabular}{@{}l" + ">{\\columncolor{deckCBody}}c" * k + ">{\\columncolor{deckABody}}c" * k + "@{}}\n\\toprule\n"
            f"& \\multicolumn{{{k}}}{{>{{\\columncolor{{deckCHead}}}}c}}{{False alarms per 1,000 samples, null streams}} & "
            f"\\multicolumn{{{k}}}{{>{{\\columncolor{{deckAHead}}}}c}}{{F1, mean and covariance drifts}}\\\\\n"
            f"\\cmidrule(lr){{2-{k + 1}}}\\cmidrule(lr){{{k + 2}-{2 * k + 1}}}\n"
            f"Detector $\\backslash$ $\\phi$ & {ph} & {ph}\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return nul, f1


# ---------------------------------------------------------------------------
# real streams (native + wearable)
# ---------------------------------------------------------------------------
def real_table(name="tab_real.tex"):
    """Main-paper table of the real streams: the six native streams with injected drift (F1, delay, FA/1k
    and rank over DECK and the 14 main baselines) and the two wearable data sets with real drift under
    serial dependence (F1 and FA/1k, the values of realdep_table; the label-based detectors are absent
    there because no detector receives labels).
    CPU part: averages and rank tests on small arrays."""
    df = load("native", "tuned")
    clock = ref_summary(df)
    df = df[df.det.isin(["DECK"] + UNSUP + SUP_MAIN)].copy()
    df["psi"] = df["psi"].fillna(-1.0)
    g = df.groupby("det")
    P = pd.DataFrame({"f1": g.f1.mean(), "delay": g.median_delay.median(), "fa": g.fa_per_1000.mean()})
    piv, ar, fr, tests = rank_table(df, "f1", "DECK")
    P["rank"] = ar
    json.dump(dict(n_cond=int(len(piv)), friedman_p=float(fr.pvalue) if fr else None,
                   summary=P.round(4).to_dict(orient="index"),
                   tests={k: {kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in v.items()}
                          for k, v in tests.items()}),
              open(os.path.join(RES, "summary_native_tuned.json"), "w"), indent=1)
    wear = {}
    for bench in ("pamap", "dalia"):
        w = load(bench, "tuned")
        wc = ref_summary(w)
        w = w[w.det.isin(["DECK"] + UNSUP)]
        gw = w.groupby("det")
        wear[bench] = (pd.DataFrame({"f1": gw.f1.mean(), "fa": gw.fa_per_1000.mean()}), wc)
    dets = [d for d in ["DECK"] + UNSUP + SUP_MAIN if d in P.index]
    order = sorted([d for d in dets if d != "DECK"], key=lambda d: P.loc[d, "rank"]) + ["DECK"]
    lines = []
    for d in order:
        s = P.loc[d]
        cells = [show(d), fmt(s.f1, 3, is_best(list(P.f1), s.f1)),
                 fmt_int(s.delay, is_best(list(P.delay), s.delay, False, 0.5)),
                 fmt(s.fa, 3, is_best(list(P.fa), s.fa, False)),
                 fmt(s["rank"], 2, is_best(list(P["rank"]), s["rank"], False, 5e-3))]
        for bench, (W, _) in wear.items():
            if d not in W.index:
                cells += ["--"] * 2
                continue
            cells.append(fmt(W.loc[d, "f1"], 3, is_best(list(W.f1), W.loc[d, "f1"])))
            cells.append(fmt(W.loc[d, "fa"], 3, is_best(list(W.fa), W.loc[d, "fa"], False)))
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        if d == "DECK":
            ref = [show(REF) + " (data-blind)"]
            ref += ["--"] * 4 if clock is None else [fmt(clock.f1, 3), fmt_int(clock.delay), fmt(clock.fa, 3), "--"]
            for bench, (_, wc) in wear.items():
                ref += ["--"] * 2 if wc is None else [fmt(wc.f1, 3), fmt(wc.fa, 3)]
            lines.append("\\midrule")
            lines.append(" & ".join(ref) + " \\\\")
            lines.append("\\midrule")
        lines.append(pre + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l" + ">{\\columncolor{deckABody}}c" * 4 + ">{\\columncolor{deckBBody}}c" * 2
            + ">{\\columncolor{deckCBody}}c" * 2 + "@{}}\n\\toprule\n"
            "& \\multicolumn{4}{>{\\columncolor{deckAHead}}c}{Native, injected drift} & "
            "\\multicolumn{2}{>{\\columncolor{deckBHead}}c}{PAMAP2} & "
            "\\multicolumn{2}{>{\\columncolor{deckCHead}}c}{PPG-DaLiA}\\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
            "Detector & F1 & Delay & FA/1k & Rank & F1 & FA/1k & F1 & FA/1k\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return P


def realdep_table(name="tab_realdep.tex"):
    """Real drift under serial dependence (experiments/run_r8.sh, rules in results/r8_realdep_rule.md):
    the benches "pamap" and "dalia", each scored once.  No detector receives the activity labels, which
    define the change points, so the label-based detectors are absent.  Same columns and conventions as
    real_table.  CPU part: averages and rank tests on small arrays."""
    heads = {"pamap": "Eight PAMAP2 streams", "dalia": "15 PPG-DaLiA streams"}
    parts, clocks = {}, {}
    for bench in heads:
        df = load(bench, "tuned")
        clocks[bench] = ref_summary(df)
        df = df[df.det.isin(["DECK"] + UNSUP)].copy()
        df["psi"] = df["psi"].fillna(-1.0)
        g = df.groupby("det")
        parts[bench] = pd.DataFrame({"f1": g.f1.mean(), "delay": g.median_delay.median(), "fa": g.fa_per_1000.mean(),
                                     "prec": g.precision.mean(), "rec": g.recall.mean()})
        piv, ar, fr, tests = rank_table(df, "f1", "DECK")
        parts[bench]["rank"] = ar
        json.dump(dict(n_cond=int(len(piv)), friedman_p=float(fr.pvalue) if fr else None,
                       summary=parts[bench].round(4).to_dict(orient="index"),
                       clock=None if clocks[bench] is None else clocks[bench].round(4).to_dict(),
                       tests={k: {kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in v.items()}
                              for k, v in tests.items()}),
                  open(os.path.join(RES, f"summary_{bench}_tuned.json"), "w"), indent=1)
    first = list(heads)[0]
    dets = [d for d in ["DECK"] + UNSUP if d in parts[first].index]
    order = sorted([d for d in dets if d != "DECK"], key=lambda d: parts[first].loc[d, "rank"]) + ["DECK"]
    lines = []
    for d in order:
        cells = [show(d)]
        for bench in heads:
            P = parts[bench]
            s = P.loc[d]
            cells.append(fmt(s.f1, 3, is_best(list(P.f1), s.f1)))
            cells.append(fmt_int(s.delay, is_best(list(P.delay), s.delay, False, 0.5)))
            cells.append(fmt(s.fa, 3, is_best(list(P.fa), s.fa, False)))
            cells.append(fmt(s["rank"], 2, is_best(list(P["rank"]), s["rank"], False, 5e-3)))
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        if d == "DECK":
            ref = [show(REF) + " (data-blind)"]
            for bench in heads:
                c = clocks[bench]
                ref += (["--"] * 4 if c is None else [fmt(c.f1, 3), fmt_int(c.delay), fmt(c.fa, 3), "--"])
            lines.append("\\midrule")
            lines.append(" & ".join(ref) + " \\\\")
            lines.append("\\midrule")
        lines.append(pre + " & ".join(cells) + " \\\\")
    hb = list(heads.values())
    head = ("\\begin{tabular}{@{}l" + ">{\\columncolor{deckABody}}c" * 4 + ">{\\columncolor{deckBBody}}c" * 4 + "@{}}\n\\toprule\n"
            "& \\multicolumn{4}{>{\\columncolor{deckAHead}}c}{" + hb[0] + "} & "
            "\\multicolumn{4}{>{\\columncolor{deckBHead}}c}{" + hb[1] + "}\\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
            "Detector & F1 & Delay & FA/1k & Rank & F1 & Delay & FA/1k & Rank\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return parts


# ---------------------------------------------------------------------------
# all seven label-based detectors (supplement)
# ---------------------------------------------------------------------------
def labelbased_table(name="tab_labelbased.tex"):
    """Semi-synthetic F1, precision, recall, delay and FA/1k plus the native F1 of the seven
    label-based detectors and DECK.  W/T/L and the Holm-corrected Wilcoxon p-values compare DECK with
    each of the seven on the semi-synthetic realizations (a family of seven tests)."""
    dets = ["DECK"] + SUP
    usp = load("usp", "tuned")
    usp = usp[usp.det.isin(dets)]
    _, _, _, tests = rank_table(usp, "f1", "DECK")
    g = usp.groupby("det")
    S = pd.DataFrame({"f1": g.f1.mean(), "prec": g.precision.mean(), "rec": g.recall.mean(),
                      "delay": g.median_delay.median(), "fa": g.fa_per_1000.mean()})
    real = ["native"]
    for bench in real:
        d = load(bench, "tuned")
        S[bench] = d[d.det.isin(dets)].groupby("det").f1.mean()
    cols = {"f1": True, "prec": True, "rec": True, "delay": False, "fa": False}
    cols.update({b: True for b in real})
    order = sorted([d for d in SUP if d in S.index], key=lambda d: -S.loc[d, "f1"]) + ["DECK"]
    lines = []
    for d in order:
        s = S.loc[d]
        cells = [show(d)]
        for c, hi in cols.items():
            v = s[c]
            if c == "delay":
                cells.append(fmt_int(v, is_best(list(S[c]), v, hi, 0.5)))
            else:
                cells.append(fmt(v, 3, is_best(list(S[c]), v, hi)))
        if d == "DECK":
            cells += ["--", "--"]
            lines.append("\\midrule")
        else:
            t = tests[d]
            cells.append(f"{t['wins']}/{t['ties']}/{t['losses']}")
            cells.append("$<$0.001" if t["p_holm"] < 1e-3 else f"{t['p_holm']:.3f}")
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        lines.append(pre + " & ".join(cells) + " \\\\")
    nr = len(real)
    head = ("\\begin{tabular}{@{}l" + ">{\\columncolor{deckABody}}c" * 5 + ">{\\columncolor{deckBBody}}c" * nr
            + ">{\\columncolor{deckDBody}}c" * 2 + "@{}}\n\\toprule\n"
            "& \\multicolumn{5}{>{\\columncolor{deckAHead}}c}{Semi-synthetic} & "
            + ("\\multicolumn{2}{>{\\columncolor{deckBHead}}c}{Real, F1}" if nr == 2
               else "\\multicolumn{1}{>{\\columncolor{deckBHead}}c}{Native}")
            + " & \\multicolumn{2}{>{\\columncolor{deckDHead}}c}{Against DECK}\\\\\n"
            f"\\cmidrule(lr){{2-6}}\\cmidrule(lr){{7-{6 + nr}}}\\cmidrule(lr){{{7 + nr}-{8 + nr}}}\n"
            "Detector & F1 & Prec. & Rec. & Delay & FA/1k & " + "F1"
            + " & W/T/L & $p_{\\mathrm{Holm}}$\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return S, tests



# ---------------------------------------------------------------------------
# tuning grids and selected values (supplement)
# ---------------------------------------------------------------------------
GRID_TEXT = {
    "DECK": ("one search per regime around the previous design. "
             "$\\Theta_0$: $A\\in\\{20\\mathrm{k},100\\mathrm{k},500\\mathrm{k},2.5\\mathrm{M}\\}$; "
             "$(n_0,m_0)\\in\\{(800,400),(1000,500),(1200,600),(1600,800)\\}$; whitened kernels "
             "none, $\\{k_{\\mathrm{lin}}\\}$, $\\{k_{\\mathrm{lin}},k_{\\mathrm{sq}}\\}$ or "
             "$\\{k_{\\mathrm{lin}},k_{\\mathrm{sq}},k_{\\mathrm{wG}}\\}$; moving reference at lag 1; relevance threshold "
             "$\\delta\\in\\{0.001,0.002,0.003,0.005\\}$. "
             "$\\Theta_1$: $A\\in\\{2\\mathrm{k},5\\mathrm{k},20\\mathrm{k}\\}$; "
             "$(n_0,m_0)\\in\\{(600,300),(800,400),(1000,400),(1000,500),(1200,400)\\}$; the same kernel sets; "
             "lag 1. $\\Theta_2$: $A\\in\\{2\\mathrm{k},20\\mathrm{k},100\\mathrm{k}\\}$; "
             "$(n_0,m_0)\\in\\{(300,150),(400,200),(600,300),(800,400),(1000,400),(1200,600)\\}$; "
             "whitened kernels none or $\\{k_{\\mathrm{lin}},k_{\\mathrm{sq}}\\}$; lags 0, 1 and 2; $\\varrho=1$ and the switch rule throughout. "
             "After the search the targets of $\\Theta_1$ and $\\Theta_2$ were set to $20\\mathrm{k}$ by rule "
             "and the used part to at most three gaps"),
    "Raw-MMD": "windows of DECK; $A\\in\\{2\\mathrm{k},5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k},2.5\\mathrm{M},12.5\\mathrm{M}\\}$",
    "WB-MMD": ("$\\varrho=5$ windows of DECK with $A\\in\\{5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k}\\}$ and "
               "$l\\in\\{\\mathrm{auto},20\\}$; balanced windows with $A\\in\\{2\\mathrm{k},\\dots,500\\mathrm{k}\\}$ and $l=\\mathrm{auto}$"),
    "Scan-B": ("$B_0\\in\\{30,50,100,200,400,600\\}$; "
               "$A\\in\\{5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k},2.5\\mathrm{M},12.5\\mathrm{M},62.5\\mathrm{M}\\}$"),
    "NEWMA": "$B\\in\\{30,50,100,200,400,800\\}$; $A\\in\\{2\\mathrm{k},5\\mathrm{k},10^5,10^7\\}$",
    "CTM": "$A\\in\\{5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k},2.5\\mathrm{M}\\}$; betting plug-in or jumper",
    "FoMED-TKDE": "block $\\in\\{$none$,5,10,20\\}$; $\\alpha\\in\\{0.05,0.01,10^{-3},10^{-4}\\}$",
    "KSWIN": ("$\\alpha\\in\\{10^{-4},5\\cdot10^{-4},10^{-3},0.005,0.01\\}$; "
              "(window, stat.) $\\in\\{(100,30),(200,50),(400,100),(800,200),(1600,400),(3000,750)\\}$"),
    "DriftLens": "window $w\\in\\{100,150,300,500,800\\}$; margin $\\in\\{-0.25,-0.1,0,0.1,0.25,0.5,1\\}$",
    "QT-EWMA": "$K=32$; $N\\in\\{500,1000,2000,3000\\}$; $\\lambda\\in\\{0.005,0.01,0.03,0.1\\}$; $A\\in\\{5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k}\\}$",
    "QuantTree": ("$K=32$; $N\\in\\{500,1000,2000\\}$; $\\nu\\in\\{32,64,\\dots,2048\\}$; "
                  "$A\\in\\{2\\mathrm{k},5\\mathrm{k},20\\mathrm{k},100\\mathrm{k}\\}$"),
    "EI-kMeans": ("$N\\in\\{500,1000,2000,3000\\}$; $W\\in\\{100,200,400,800,1600\\}$; "
                  "$A\\in\\{5\\mathrm{k},20\\mathrm{k},100\\mathrm{k},500\\mathrm{k}\\}$"),
    "Clock": "period $P\\in\\{500,750,\\dots,2000,2500,\\dots,4000,5000,6000\\}$ (data-blind)",
    "DDM": "threshold $\\in\\{0.5,1,1.5,2,2.5,3,4\\}$; warm start $\\in\\{30,100,300,1000,3000\\}$",
    "EDDM": "$(\\alpha,\\beta)\\in\\{(0.90,0.80),(0.95,0.90),(0.98,0.95),(0.99,0.97)\\}$",
    "ADWIN": "$\\delta\\in\\{0.0005,0.002,0.01,0.05\\}$",
    "HDDM-A": "drift confidence $\\in\\{10^{-6},10^{-5},10^{-4},10^{-3},10^{-2},0.05,0.1\\}$",
    "HDDM-W": "$\\lambda\\in\\{0.002,0.005,0.01,0.02,0.05\\}$; drift confidence $\\in\\{10^{-3},10^{-2},0.05\\}$",
    "PH": "threshold $\\in\\{5,10,25,50,100\\}$; $\\delta\\in\\{0.0005,0.005,0.05,0.5\\}$",
    "STEPD": "$\\alpha\\in\\{0.0003,0.003,0.01,0.03,0.1,0.3,0.5\\}$; window $\\in\\{10,20,\\dots,800,1600\\}$",
}
PNAME = {"arl0": "$A$", "n0": "$n_0$", "m0": "$m_0$", "l": "$l$", "B0": "$B_0$", "B": "$B$",
         "betting": "", "block": "block", "alpha": "$\\alpha$", "window_size": "window",
         "stat_size": "stat.", "w": "$w$", "margin": "margin", "drift_threshold": "threshold",
         "warm_start": "warm start", "beta": "$\\beta$", "delta": "$\\delta$",
         "drift_confidence": "conf.", "lambda_val": "$\\lambda$", "threshold": "threshold",
         "alpha_drift": "$\\alpha$", "window": "window", "ref_cur_ratio": "$\\varrho$",
         "run_rule": "rule", "stats": "kernels", "K": "$K$", "N": "$N$", "nu": "$\\nu$", "lam": "$\\lambda$",
         "W": "$W$", "period": "$P$",
         # relevance screen of regime 2, in the symbols of the paper
         "vk": "$\\kappa$", "vq": "$\\gamma$", "vm": "$v_m$", "vn": "$v_n$"}
SKIP_P = {"burnin", "warning_confidence", "lag", "rel", "grow", "dep", "ld", "run_rule", "r_used",
          # fixed parts of the screen (look-back, filter, minimum of eight boundaries, step v_m/4)
          "vback", "veto", "vk0", "vp", "vstep"}


def _pval(k, v):
    if v is None:
        return "none"
    if k == "run_rule":
        return {0: "switch", 1: "single"}.get(int(v), str(v))
    if k == "stats":   # whitened kernels of DECK: linear (lin), squared linear (cov), Gaussian (wg)
        names = {"lin": "k_{\\mathrm{lin}}", "cov": "k_{\\mathrm{sq}}", "wg": "k_{\\mathrm{wG}}"}
        return ("$\\{" + ",".join(names[x] for x in v.split(",")) + "\\}$") if v else "none"
    if isinstance(v, float) and k in ("arl0",):
        return f"{v:,.0f}"
    if isinstance(v, float) and 0 < v < 1e-3 and abs(math.log10(v) - round(math.log10(v))) < 1e-9:
        return f"$10^{{{int(round(math.log10(v)))}}}$"   # as the grids are written
    if isinstance(v, float):
        return f"{v:g}"
    return str(v).replace("plugin", "plug-in")


def _breakable(s: str) -> str:
    """Allow a line break after each comma that separates the items of a set inside math
    (commas inside a pair such as (300,60) stay unbreakable), so that long sets wrap in a p-column."""
    out, in_math, depth = [], False, 0
    for i, ch in enumerate(s):
        out.append(ch)
        if ch == "$":
            in_math = not in_math
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and in_math and depth == 0 and s[i - 1] != "{" and not s[i + 1:i + 2] == "}":
            out.append("\\allowbreak ")
    return "".join(out)


def _tuning_scores():
    """Mean F1 of every detector's selected configuration on the 94 tuning realizations (32 held-out,
    48 development and 14 native-order development), per set and pooled.  The baselines come from the
    stage-3 records (experiments/stage3b.py), DECK from its frozen design (experiments/deck_tuning.py)."""
    from experiments.stage3b import records
    tuned = json.load(open(os.path.join(RES, "tuned.json")))
    A = records()
    out = {}
    for d in UNSUP + SUP + [REF]:
        g = A[(A.det == d) & (A.params == json.dumps(tuned[d], sort_keys=True))]
        per = g.groupby("bench").f1.mean()
        out[d] = dict(heldout=per.get("heldout", np.nan), dev2=per.get("dev2", np.nan),
                      devnat=per.get("devnat", np.nan), pooled=g.f1.mean(), n=len(g))
    # DECK: the final design (sixth look) on the same 94 realizations (experiments/deck_r6.py)
    fz = json.load(open(os.path.join(RES, "summary_deck_r6.json")))["tuning"]
    out["DECK"] = dict(heldout=fz["heldout"]["final"]["f1"], dev2=fz["dev2"]["final"]["f1"],
                       devnat=fz["devnat"]["final"]["f1"], pooled=fz["pooled"]["final"]["f1"],
                       n=fz["pooled"]["final"]["n"])
    return out


def grids_table(name="tab_grids.tex"):
    tuned = json.load(open(os.path.join(RES, "tuned.json")))
    sc = _tuning_scores()
    ext = json.load(open(os.path.join(RES, "devloop", "ext_baselines_cfg.json")))
    deck_n = json.load(open(os.path.join(RES, "summary_deck_tuning.json")))["regimes"]
    lines = []
    for d in ["DECK"] + UNSUP + SUP + [REF]:
        if d not in tuned:
            continue
        p = tuned[d]

        def _sel(q):
            return ", ".join((f"{PNAME.get(k, k)} {_pval(k, v)}".strip()) for k, v in sorted(q.items())
                             if k not in SKIP_P)
        if d == "DECK":
            # one configuration per burn-in regime: Theta_0 (g = 0), Theta_1 (g > 0, resolved correlogram)
            # and Theta_2 (g > 0, unresolved correlogram)
            th0 = {k: v for k, v in p.items() if k not in ("dep", "ld")}
            sel = f"$\\Theta_0$: {_sel(th0)}; $\\Theta_1$: {_sel(p['dep'])}; $\\Theta_2$: {_sel(p['ld'])}"
            n = sum(int(deck_n[r]["n_candidates"]) for r in deck_n)
        else:
            sel = _sel(p)
            g = {json.dumps(c, sort_keys=True) for c in B.grid(d)}
            n = len(g | {json.dumps(c, sort_keys=True) for c in ext.get(d, [])})
        if n_n := sc[d]["n"]:
            assert n_n == 94, (d, n_n)
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        lines.append(pre + f"{show(d)} & {n} & {_breakable(GRID_TEXT[d])} & {sel} & {sc[d]['pooled']:.3f} \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}p{6.6cm}"
            ">{\\columncolor{deckBBody}}p{4.4cm}>{\\columncolor{deckBBody}}c@{}}\n\\toprule\n"
            "& \\multicolumn{2}{>{\\columncolor{deckAHead}}c}{Searched} & \\multicolumn{2}{>{\\columncolor{deckBHead}}c}{Selected}\\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Detector & Configs & Values & Values & F1\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
# dependence estimates per stream family (supplement)
# ---------------------------------------------------------------------------
def streams_table(name="tab_streams.tex"):
    rows = []
    usp = load("usp", "tuned")
    usp = usp[usp.det == "DECK"]
    for (st, psi), g in usp.groupby(["stream", "psi"]):
        rows.append(("Semi-synthetic", f"{st}, $\\psi={psi:g}$", g))
    nat = load("native", "tuned")
    nat = nat[nat.det == "DECK"]
    for st, g in nat.groupby("stream"):
        rows.append(("Native", st, g))
    ar = load("ar", "default")
    ar = ar[ar.det == "DECK"]
    for psi, g in ar.groupby("psi"):
        rows.append(("AR(1)", f"$\\phi={psi:g}$", g))
    conf = load("conf", "tuned")
    conf = conf[conf.det == "DECK"]
    short = {"NonInvasiveFetalECGThorax1": "FetalECGThorax1", "ChlorineConcentration": "ChlorineConc."}
    for (st, psi), g in conf.groupby(["stream", "psi"]):
        rows.append(("Confirmation", f"{short.get(st, st)}, $\\psi={psi:g}$", g))
    lines, last = [], None
    for fam, lab, g in rows:
        if last is not None and fam != last:
            lines.append("\\midrule")
        last = fam
        med = lambda c: float(np.nanmedian(pd.to_numeric(g[c], errors="coerce")))
        # regime of the burn-in verdict (0: g = 0, 1: resolved range, 2: unresolved range); all regimes seen
        regs = ", ".join(str(int(x)) for x in sorted(pd.to_numeric(g["branch"], errors="coerce").dropna().unique()))
        lines.append(f"{fam if lines == [] or lines[-1] == '\\midrule' else ''} & {lab} & {med('theta_hat'):.1f} & "
                     f"{med('q_hat'):.0f} & {med('gap'):.0f} & {med('b'):.0f} & {regs} \\\\")
    head = ("\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
            "Family & Stream & $\\hat\\theta$ & $\\hat q$ & $g$ & $b$ & Regime\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
# ablation (main paper, EQ-4)
# ---------------------------------------------------------------------------
ABL = ["DECK", "DECK-v5", "DECK-u1", "DECK-2reg", "DECK-nostats", "DECK-1k", "DECK-iid", "DECK-pw", "DECK-single",
       "DECK-v3", "DECK-v2", "DECK-v1"]


ABL_SHOW = {"DECK": "DECK", "DECK-v5": "No relevance screen", "DECK-u1": "Used part $u=g$", "DECK-2reg": "Two regimes",
            "DECK-nostats": "No whitened kernels",
            "DECK-1k": "One kernel", "DECK-iid": "$b=1$", "DECK-pw": "Politis--White", "DECK-single": "Single rule",
            "DECK-v3": "Look-4 design", "DECK-v2": "Look-2 design", "DECK-v1": "First design"}


def ablation_table(name="tab_ablation.tex"):
    """F1 of every DECK variant on the confirmation streams by psi with the false alarms at psi=0.9, on the
    semi-synthetic streams by psi, AR(1) null FA for phi>=0.8 and AR(1) F1 at A=20,000, and the F1 on the native
    streams."""
    usp = load("usp", "tuned")
    usp = usp[usp.det.isin(ABL)]
    conf = load("conf", "tuned")
    conf = conf[conf.det.isin(ABL)]
    ar = load("ar", "default")
    ar = ar[ar.det.isin(ABL)]
    real = {b: load(b, "tuned") for b in ("native",)}
    res = {}
    for d in ABL:
        u = usp[usp.det == d]
        c_ = conf[conf.det == d]
        a = ar[ar.det == d]
        res[d] = dict(
            c_0=c_[c_.psi == 0.0].f1.mean(), c_9=c_[c_.psi == 0.9].f1.mean(),
            c_fa=c_[c_.psi == 0.9].fa_per_1000.mean(),
            f1_0=u[u.psi == 0.0].f1.mean(), f1_9=u[u.psi == 0.9].f1.mean(),
            fa_9=u[u.psi == 0.9].fa_per_1000.mean(),
            ar_fa=a[(a.kind == "null") & (a.psi >= 0.8)].fa_per_1000.mean(),
            ar_f1=a[a.kind != "null"].f1.mean())
        for b, R in real.items():
            r = R[R.det == d]
            res[d][b] = r.f1.mean() if len(r) else np.nan
    # the false alarms on the dependent confirmation streams (c_fa) stay in summary_ablation.json and in the text
    cols = {"c_0": True, "c_9": True, "f1_0": True, "f1_9": True, "ar_fa": False, "ar_f1": True,
            "native": True}
    lines = []
    for d in ABL:
        cells = [ABL_SHOW[d]]
        for c, hi in cols.items():
            v = res[d][c]
            cells.append(fmt(v, 3, is_best([res[x][c] for x in ABL], v, hi)))
        pre = "\\rowcolor{deckOurs}" if d == "DECK" else ""
        if d == "DECK-v3":   # earlier designs below the rule; the one-step ablations above it
            lines.append("\\midrule")
        lines.append(pre + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c"
            ">{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c>{\\columncolor{deckBBody}}c@{}}\n\\toprule\n"
            "& \\multicolumn{2}{>{\\columncolor{deckDHead}}c}{Confirm., F1} & \\multicolumn{2}{>{\\columncolor{deckAHead}}c}{Semi-syn., F1} "
            "& \\multicolumn{2}{>{\\columncolor{deckCHead}}c}{AR(1)} "
            "& \\multicolumn{1}{>{\\columncolor{deckBHead}}c}{Native}\\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\n"
            "Variant & $\\psi{=}0$ & $0.9$ & $\\psi{=}0$ & $0.9$ & FA/1k & F1 & F1\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    json.dump({d: {k: float(v) for k, v in r.items()} for d, r in res.items()},
              open(os.path.join(RES, "summary_ablation.json"), "w"), indent=1)
    return res


# ---------------------------------------------------------------------------
# encoder study (supplement)
# ---------------------------------------------------------------------------
ENC_SHOW = {"DECK@raw": "Raw features", "DECK@pca32": "Principal components, $d=32$", "DECK@rp64": "Random projection, $d=64$",
            "DECK@tiny": "Chronos-Bolt tiny", "DECK@mini": "Chronos-Bolt mini",
            "DECK@small": "Chronos-Bolt small", "DECK@base": "Chronos-Bolt base"}


def encoder_table(name="tab_encoder.tex"):
    df = load("enc", "tuned")
    res = {}
    for d in B.ENC_DETS:
        g = df[df.det == d]
        if g.empty:
            continue
        res[d] = dict(f1_0=g[g.psi == 0.0].f1.mean(), f1_9=g[g.psi == 0.9].f1.mean(),
                      f1=g.f1.mean(), fa=g.fa_per_1000.mean(), delay=g.median_delay.median(),
                      rt=g.runtime.mean(), n=len(g))
    dets = list(res)
    cols = {"f1_0": (True, 3), "f1_9": (True, 3), "f1": (True, 3), "fa": (False, 3)}
    lines = []
    for d in dets:
        cells = [ENC_SHOW[d]]
        for c, (hi, nd) in cols.items():
            v = res[d][c]
            cells.append(fmt(v, nd, is_best([res[x][c] for x in dets], v, hi)))
        cells.append(fmt_int(res[d]["delay"], is_best([res[x]["delay"] for x in dets], res[d]["delay"], False, 0.5)))
        pre = "\\rowcolor{deckOurs}" if d == "DECK@raw" else ""
        lines.append(pre + " & ".join(cells) + " \\\\")
        if d == "DECK@rp64":
            lines.append("\\midrule")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c@{}}\n\\toprule\n"
            "Features of DECK & F1, $\\psi{=}0$ & F1, $\\psi{=}0.9$ & F1 & FA/1k & Delay\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # paired Wilcoxon signed-rank test of each feature map against raw features (no correction)
    key = ["stream", "kind", "psi", "seed"]
    raw = df[df.det == "DECK@raw"].set_index(key).f1.to_frame("r")
    for d in dets:
        if d != "DECK@raw":
            j = raw.join(df[df.det == d].set_index(key).f1.to_frame("o"), how="inner")
            res[d]["p_vs_raw"] = stats.wilcoxon(j.o, j.r, zero_method="zsplit").pvalue
            print(f"encoder {d}: mean F1 gain {float((j.o - j.r).mean()):+.4f}, Wilcoxon p = {res[d]['p_vs_raw']:.4f}")
    json.dump({d: {k: float(v) for k, v in r.items()} for d, r in res.items()},
              open(os.path.join(RES, "summary_encoder.json"), "w"), indent=1)
    return res


# ---------------------------------------------------------------------------
# downstream accuracy with resets (main paper, EQ-5)
# ---------------------------------------------------------------------------
def downstream_table(name="tab_downstream.tex", top=5):
    out = {}
    benches = ["usp"]
    for bench in benches:
        f = os.path.join(RES, f"downstream_{bench}.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        df["psi"] = df["psi"].astype(float).fillna(-1.0)  # real streams carry no psi
        # paired gain over "none" within each realization
        base = df[df.policy == "none"].set_index(["stream", "kind", "psi", "seed"]).acc
        df = df.join(base.rename("acc0"), on=["stream", "kind", "psi", "seed"])
        df["gain"] = 100 * (df.acc - df.acc0)
        g = df.groupby("policy")
        out[bench] = pd.DataFrame({"acc": 100 * g.acc.mean(), "gain": g.gain.mean(), "gsd": g.gain.std(),
                                   "resets": g.n_resets.mean()})
    if "usp" not in out:
        return None
    U = out["usp"]
    free = sorted([d for d in UNSUP if d in U.index], key=lambda p: -U.loc[p, "acc"])
    lab = sorted([d for d in SUP if d in U.index], key=lambda p: -U.loc[p, "acc"])
    order = ["none", "periodic", "LF"] + free + ["LB"] + lab + ["DECK", "oracle"]
    PN = {"none": "No reset", "periodic": "Every 5,000 samples", "oracle": "At true change points (oracle)"}
    lines = []
    cand = [p for p in order if p not in ("oracle", "LF", "LB")]
    for p in order:
        if p == "LF":
            lines.append("\\midrule\n\\multicolumn{%d}{@{}l}{\\emph{Resets at the alarms of a label-free detector}}\\\\" % (1 + 2 * len(benches)))
            continue
        if p == "LB":
            lines.append("\\midrule\n\\multicolumn{%d}{@{}l}{\\emph{Resets at the alarms of a label-based detector}}\\\\" % (1 + 2 * len(benches)))
            continue
        if p == "DECK":
            lines.append("\\midrule")
        cells = [PN.get(p, show(p))]
        for bench in benches:
            P = out.get(bench)
            if P is None or p not in P.index:
                cells += ["--", "--"]
                continue
            v = P.loc[p, "acc"]
            cells.append(fmt(v, 2, p != "oracle" and is_best([P.loc[x, "acc"] for x in cand if x in P.index], v, True, 5e-3)))
            cells.append("0" if p == "none" else f"{P.loc[p, 'gain']:+.2f}\\,$\\pm$\\,{P.loc[p, 'gsd']:.2f}")
        pre = "\\rowcolor{deckOurs}" if p == "DECK" else ""
        if p == "oracle":
            lines.append("\\midrule")
        lines.append(pre + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c@{}}\n\\toprule\n"
            "Reset policy & Acc. (\\%) & Gain\\\\\n\\midrule\n")
    # the gain is the mean paired difference to no reset, with its standard deviation over realizations
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    json.dump({b: P.round(4).to_dict(orient="index") for b, P in out.items()},
              open(os.path.join(RES, "summary_downstream.json"), "w"), indent=1)
    return out


# ---------------------------------------------------------------------------
# sensitivity (supplement)
# ---------------------------------------------------------------------------
def sens_table(name="tab_sens.tex"):
    df = load("sens", "grid")
    df = df[df.det == "DECK"]
    # the base configuration is the tuned one of both regimes at A = 20,000; one of these keys varies
    df["var"] = df.params.map(lambda s: {k: v for k, v in json.loads(s).items() if k in ("n_pilot", "c_gap", "burnin")})
    df["vkey"] = df["var"].map(lambda v: json.dumps(v, sort_keys=True))
    VN = {"{}": "Defaults"}
    rows = []
    for vk, g in df.groupby("vkey"):
        v = json.loads(vk)
        lab = VN.get(vk) or ", ".join({"n_pilot": f"$P_0={x}$", "c_gap": f"$c_g={x:g}$", "burnin": f"Burn-in {x}"}[k]
                                      for k, x in v.items() for x in [x])
        nul = g[g.kind == "null"].groupby("psi").fa_per_1000.mean()
        rows.append((vk, lab, nul.get(0.0, np.nan), nul.get(0.5, np.nan), nul.get(0.9, np.nan),
                     g[g.kind == "mean"].f1.mean(), g[g.kind == "cov"].f1.mean(),
                     g[g.kind != "null"].median_delay.median()))
    rows.sort(key=lambda r: (r[0] != "{}", sorted(json.loads(r[0]).items())))
    lines = []
    for r in rows:
        pre = "\\rowcolor{deckOurs}" if r[0] == "{}" else ""
        lines.append(pre + f"{r[1]} & " + " & ".join(fmt(x, 3) for x in r[2:7]) + f" & {fmt_int(r[7])} \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c"
            ">{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c@{}}\n\\toprule\n"
            "& \\multicolumn{3}{>{\\columncolor{deckCHead}}c}{FA/1k, null} & \\multicolumn{3}{>{\\columncolor{deckAHead}}c}{Drift}\\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
            "Setting & $\\phi{=}0$ & $0.5$ & $0.9$ & F1 mean & F1 cov. & Delay\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------------------
# design pilots on the held-out streams (supplement)
# ---------------------------------------------------------------------------
def pilot_table(name="tab_pilots.tex"):
    pb = pd.read_csv(os.path.join(RES, "pilot", "pilot_blocks.csv"))
    pg = pd.read_csv(os.path.join(RES, "pilot", "pilot_geom.csv"))
    rows = []
    BL = [("cg1.5_r1", "$c_g=1.5$, $u=g$"), ("cg1.0_r1", "$c_g=1$, $u=g$"),
          ("cg1.5_r2", "$c_g=1.5$, $u=2g$"), ("cg1.0_r2", "$c_g=1$, $u=2g$")]
    for v, lab in BL:
        h = pb[(pb["var"] == v) & (pb.bench == "heldout")]
        a = pb[(pb["var"] == v) & (pb.bench == "ar")]
        fa = [a[np.isclose(a.psi, phi)].fa_per_1000.mean() for phi in (0.5, 0.9, 0.95)]
        rows.append(("Block rule", lab, h.f1.mean(), h.fa_per_1000.mean(), h.median_delay.median(), fa, v == "cg1.5_r1"))
    GL = [("used_1200", "used samples, $n_0=1200$"), ("used_600", "used samples, $n_0=600$"),
          ("all_1200", "all samples, $n_0=1200$"), ("all_600", "all samples, $n_0=600$")]
    for v, lab in GL:
        h = pg[pg["var"] == v]
        rows.append(("Window sizing", lab, h.f1.mean(), h.fa_per_1000.mean(), h.median_delay.median(),
                     [np.nan] * 3, v == "used_1200"))
    lines, last = [], None
    for fam, lab, f1, fa, dl, arfa, ours in rows:
        if last is not None and fam != last:
            lines.append("\\midrule")
        first = fam != last
        last = fam
        cells = [fam if first else "", lab, fmt(f1, 3), fmt(fa, 3), fmt_int(dl)] + [fmt(x, 2) for x in arfa]
        pre = "\\rowcolor{deckOurs}" if ours else ""
        lines.append(pre + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}ll>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c@{}}\n\\toprule\n"
            "& & \\multicolumn{3}{>{\\columncolor{deckAHead}}c}{Held-out streams} & "
            "\\multicolumn{3}{>{\\columncolor{deckCHead}}c}{AR(1) null, FA/1k}\\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
            "Choice & Variant & F1 & FA/1k & Delay & $\\phi{=}0.5$ & $0.9$ & $0.95$\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def pilot_rule_table(name="tab_pilots_rule.tex"):
    """Alarm rule against window balance on the held-out streams (GPU held-out grid of DECK)."""
    df = load("heldout", "grid")
    df = df[df.det == "DECK"]
    rows = [  # (label, params, ours)
        ("Single, $(1000,500)$, $\\varrho{=}1$, $A{=}5$k",
         {"arl0": 5000.0, "m0": 500, "n0": 1000, "ref_cur_ratio": 1, "run_rule": 1}, False),
        ("Switch, $(1000,500)$, $\\varrho{=}1$, $A{=}5$k",
         {"arl0": 5000.0, "m0": 500, "n0": 1000, "ref_cur_ratio": 1}, False),
        ("Single, $(1000,500)$, $\\varrho{=}1$, $A{=}20$k",
         {"arl0": 20000.0, "m0": 500, "n0": 1000, "ref_cur_ratio": 1, "run_rule": 1}, False),
        ("Switch, $(1000,500)$, $\\varrho{=}1$, $A{=}20$k",
         {"arl0": 20000.0, "m0": 500, "n0": 1000, "ref_cur_ratio": 1}, False),
        ("Single, $(1200,240)$, $\\varrho{=}5$, $A{=}20$k",
         {"arl0": 20000.0, "m0": 240, "n0": 1200, "run_rule": 1}, False),
        ("Switch, $(1200,240)$, $\\varrho{=}5$, $A{=}20$k",
         {"arl0": 20000.0, "m0": 240, "n0": 1200}, False),
    ]
    lines = []
    for lab, p, ours in rows:
        g = df[df.params == json.dumps(p, sort_keys=True)]
        if len(g) == 0:
            # these pilot runs are in results/raw/archive_stage1; the table generated from them is kept
            print(f"pilot_rule_table: no held-out runs for {p}; {name} left unchanged")
            return
        f0 = g[np.isclose(g.psi, 0.0)].f1.mean()
        f9 = g[np.isclose(g.psi, 0.9)].f1.mean()
        cells = [lab, fmt(g.f1.mean(), 3), fmt(f0, 3), fmt(f9, 3), fmt(g.fa_per_1000.mean(), 3),
                 fmt_int(g.median_delay.median())]
        lines.append(("\\rowcolor{deckOurs}" if ours else "") + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckABody}}c>{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c@{}}\n\\toprule\n"
            "Rule, $(n_0,m_0)$, ratio, target & F1 & F1, $\\psi{=}0$ & F1, $\\psi{=}0.9$ & FA/1k & Delay\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def pilot_null_table(name="tab_pilots_null.tex"):
    """False alarms per 1,000 samples of the design steps on null AR(1) streams (seeds 900-909)."""
    df = pd.read_csv(os.path.join(RES, "pilot", "pilot_v2_null.csv"))
    V = [("deck", "DECK", True), ("switch", "Previous design", False),
         ("switch_nopool", "No pooled cut-off", False), ("switch_nofloor", "Neither step", False),
         ("single", "Single rule", False), ("single_nopool", "Single, no pool", False)]
    phis = [0.0, 0.03, 0.05, 0.08, 0.1, 0.3, 0.5, 0.9, 0.95]
    lines = []
    for v, lab, ours in V:
        g = df[df["var"] == v]
        if len(g) == 0:
            raise SystemExit(f"pilot_null_table: no runs for {v}")
        fa = [g[np.isclose(g.phi, phi)].fa_per_1000.mean() for phi in phis]
        cells = [lab] + [fmt(x, 2) for x in fa]
        lines.append(("\\rowcolor{deckOurs}" if ours else "") + " & ".join(cells) + " \\\\")
    cols = "".join(">{\\columncolor{deckCBody}}c" for _ in phis)
    head = ("\\begin{tabular}{@{}l" + cols + "@{}}\n\\toprule\n"
            "Variant & " + " & ".join(f"$\\phi{{=}}{p:g}$" if i == 0 else f"${p:g}$" for i, p in enumerate(phis))
            + "\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def pilot_design_table(name="tab_pilots_design.tex", strict=True):
    """Design checks of DECK on the held-out (32) and development (96) stream realizations
    (results/dev/{heldout,dev}.jsonl, written by experiments/dev.py).  Every variant changes one
    step of the single configuration (n0, m0) = (1200, 240), ratio 5, switch rule, A = 5,000 that the
    first tuning stage had selected when the checks ran; the second row tightens the target alone.
    Mean F1 per dependence level psi.  CPU part: reading the records and averaging."""
    from experiments.dev import table
    sets = {b: table(b) for b in ("heldout", "dev")}
    rows = [  # (label, run label, ours)
        ("One configuration, $A{=}5$k", "base_A5000", True),
        ("Stricter target, $A{=}20$k", "base_A20000", False),
        ("Single rule", "r1_A5000", False),
        ("Single rule, growing reference", "g1r1_A5000", False),
        ("Localized restart", "loc240_A5000", False),
        ("E-value rule", "esr_A5000", False),
        ("Used part $u{=}2g$", "ru2_A5000", False),
        ("Used part $u{=}3g$", "ru3_A5000", False),
        ("Windows counted in all samples", "depS_A5000", False),
    ]
    need = {"heldout": 32, "dev": 96}
    lines = []
    for lab, key, ours in rows:
        cells = [lab]
        for b in ("heldout", "dev"):
            g = sets[b][sets[b].label == key]
            if len(g) != need[b]:
                msg = f"pilot_design_table: {key} has {len(g)} of {need[b]} runs on {b}"
                if strict:
                    raise SystemExit(msg)
                print("warning:", msg)
            for psi in (0.0, 0.9):
                gp = g[np.isclose(g.psi, psi)]
                cells.append(fmt(gp.f1.mean() if len(gp) else None, 3))
        lines.append(("\\rowcolor{deckOurs}" if ours else "") + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
            ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{Held-out} & \\multicolumn{2}{c}{Development}\\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n"
            "Variant & $\\psi{=}0$ & $\\psi{=}0.9$ & $\\psi{=}0$ & $\\psi{=}0.9$\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def stage3_table(name="tab_stage3.tex", out="summary_stage3.json"):
    """Three tuning stages of every baseline.  Stage 1: the held-out optimum of the full grid (32
    realizations).  Stages 2 and 3: the five best held-out configurations ran on the 48 development and
    the 14 native-order development realizations, and each baseline kept the one with the highest mean
    F1 over all 94.  The column "Changed" states whether stage 3 moved the stage-2 selection
    (results/tuning_report.txt).  DECK has one row, the frozen three-regime design; its per-regime
    selection is in results/summary_deck_tuning.json.  CPU part: averaging the loaded records."""
    from experiments.stage2 import _rank
    H = load("heldout", "grid")
    tuned = json.load(open(os.path.join(RES, "tuned.json")))
    st2 = {}
    for line in open(os.path.join(RES, "tuning_report.txt")):
        parts = line.split(None, 4)
        if len(parts) == 5 and "|" not in parts[0]:
            st2[parts[0]] = json.dumps(json.loads(parts[4]), sort_keys=True)
    sc = _tuning_scores()
    lines, res = [], {}
    for d in ["DECK"] + UNSUP + SUP + [REF]:
        s = sc[d]
        if d == "DECK":
            f1_s1, changed = np.nan, None
        else:
            f1_s1 = float(_rank(H[H.det == d]).iloc[0]["f1"])
            changed = json.dumps(tuned[d], sort_keys=True) != st2[d]
        res[d] = dict(stage1_f1=f1_s1, heldout=s["heldout"], dev2=s["dev2"], devnat=s["devnat"],
                      pooled=s["pooled"], n=s["n"], changed=changed,
                      selected=tuned[d] if d != "DECK" else None, stage2=st2.get(d))
        cells = [show(d), fmt(f1_s1, 3), fmt(s["heldout"], 3), fmt(s["dev2"], 3), fmt(s["devnat"], 3),
                 fmt(s["pooled"], 3), "--" if changed is None else ("yes" if changed else "no")]
        lines.append(("\\rowcolor{deckOurs}" if d == "DECK" else "") + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c>{\\columncolor{deckCBody}}c"
            ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}cc@{}}\n\\toprule\n"
            " & Stage 1 & \\multicolumn{4}{c}{Selected configuration} & \\\\\n"
            "\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}\n"
            "Detector & Held-out & Held-out & Develop. & Native & Pooled & Changed\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    json.dump(res, open(os.path.join(RES, out), "w"), indent=1, default=float)
    return res


def timer_table(name="tab_timer.tex"):
    """Timer diagnosis on development data (results/summary_deck_final.json, experiments/deck_final.py):
    the dependent regimes of the narrow-spacing tuning sets and the wide-spacing development benchmark."""
    S = json.load(open(os.path.join(RES, "summary_deck_final.json")))
    S6 = json.load(open(os.path.join(RES, "summary_deck_r6.json")))
    N, W = S["timer_narrow"], S["devwide"]
    # the row of DECK is the final design (sixth look, experiments/deck_r6.py)
    # and the row of the repaired design is the look-5 design of summary_deck_final.json
    N["look5"], W["look5"] = N["final"], W["final"]
    N["final"], W["final"] = S6["timer_narrow"]["final"], S6["devwide"]["final"]
    rows = [("Look-4 design", "look4", False), ("Repaired design", "look5", False), ("WB-MMD", "wb", False),
            ("Clock (data-blind)", "clock", False), ("DECK", "final", True)]
    pct = lambda d: "--" if not d else f"{100 * d['share']:.0f}"
    lines = []
    for lab, k, ours in rows:
        n, w = N[k], W[k]
        cells = [lab, fmt(n["score"]["f1"], 3), pct(n.get("first")), fmt(n.get("own_timer"), 3),
                 fmt(w["all"]["f1"], 3), fmt(w["dep"]["f1"], 3), pct(w.get("first_dep")), fmt(w["all"]["fa"], 3)]
        if k == "final":
            lines.append("\\midrule")
        lines.append(("\\rowcolor{deckOurs}" if ours else "") + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c"
            ">{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c@{}}\n\\toprule\n"
            "& \\multicolumn{3}{>{\\columncolor{deckBHead}}c}{Narrow gaps, dependent} & \\multicolumn{4}{>{\\columncolor{deckDHead}}c}{Wide gaps}\\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n"
            "Detector & F1 & First & Timer & F1 & F1 dep. & First & FA/1k\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def screen_table(name="tab_screen.tex"):
    """Sixth design round on development data (results/summary_deck_r6.json, experiments/deck_r6.py): mean F1
    per group of regime-2 development realizations, the alarms on the AR(1) null streams of the regime, and
    the wide-gap native-order development benchmark (28 streams, all regimes)."""
    S = json.load(open(os.path.join(RES, "summary_deck_r6.json")))
    R, D = S["selection"]["rows"], S["devnatwide"]["detectors"]
    rows = [("No relevance screen", "look5", "DECK-v5", False), ("WB-MMD", "WB-MMD", "WB-MMD", False),
            ("Raw-MMD", "Raw-MMD", "Raw-MMD", False), ("Clock (data-blind)", "Clock", "Clock", False),
            ("DECK", "final", "DECK", True)]
    ranked = [k for _, k, _, _ in rows if k != "Clock"]
    lines = []
    for lab, k, d, ours in rows:
        cells = [lab]
        for g in ("wide", "narrow", "resamp", "ar"):
            v = R[k]["groups"][g]
            cells.append(fmt(v, 3, k != "Clock" and is_best([R[x]["groups"][g] for x in ranked], v, True)))
        cells.append("--" if R[k]["null_alarms"] is None or k == "Clock" else str(R[k]["null_alarms"]))
        cells.append(fmt(D[d]["f1"], 3, k != "Clock" and is_best([D[x]["f1"] for x in ("DECK-v5", "WB-MMD", "Raw-MMD", "DECK")],
                                                                D[d]["f1"], True)))
        cells.append(fmt(D[d]["fa_per_1000"], 3))
        if ours:
            lines.append("\\midrule")
        lines.append(("\\rowcolor{deckOurs}" if ours else "") + " & ".join(cells) + " \\\\")
    n = R["final"]["n"]
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c>{\\columncolor{deckBBody}}c"
            ">{\\columncolor{deckBBody}}c>{\\columncolor{deckCBody}}c"
            ">{\\columncolor{deckDBody}}c>{\\columncolor{deckDBody}}c@{}}\n\\toprule\n"
            "& \\multicolumn{4}{>{\\columncolor{deckBHead}}c}{Unresolved regime, F1} & \\multicolumn{1}{>{\\columncolor{deckCHead}}c}{Null} "
            "& \\multicolumn{2}{>{\\columncolor{deckDHead}}c}{Wide, native}\\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-8}\n"
            f"Detector & Wide & Narrow & Resam. & AR(1) & Alarms & F1 & FA/1k\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("screen table: group sizes", n, "| null streams", S["selection"]["null_streams"], "allowed",
          round(S["selection"]["null_allowed"], 1), "bound", S["selection"]["null_bound"])


def looks_table(name="tab_looks.tex", out="summary_looks.json"):
    """The seven looks at the test benchmarks.  Look 7 (experiments/run_r7.sh, results/r7_look7_rule.md) scored
    the candidate DECK-r7 (records raw/<bench>__<mode>_r7.jsonl), which a rule fixed before the run rejected;
    DECK stayed the design of look 6.  Earlier text, kept:
    The six looks at the first four test benchmarks (look 4: DECK-v3 in the current files, level 0.5 in the
    dependent regimes; look 5: DECK-v5, the corrected level; look 6: DECK, look 5 with the relevance screen in
    the unresolved regime).  Earlier text of this docstring, kept:
    The four test looks of the revision.  Look 0: one configuration for all streams (archive_stage1).
    Look 1: the previous design (DECK-v2 in the current
    record files).  Look 2: the version whose Theta_2 came from the regime-2 development realizations
    alone (DECK3 in raw/<bench>__<mode>_r2.jsonl).  Look 3: the final design (DECK in the current files).
    Every look is compared with the 14 main baselines in their final (stage-3) configurations, so the
    counts of look 1 differ from those first reported against the stage-2 configurations.
    CPU part: averaging and rank tests on small arrays."""
    from experiments.devloop import MAIN14 as _M
    MAIN14 = [d for d in _M if d in UNSUP + SUP_MAIN]  # the reported main baselines
    res, lines = {}, []
    # Look 0: one configuration for all streams, A=5000 and (1200,240) with rho=5 (raw/archive_stage1).
    # It covered the semi-synthetic, native and AR(1) streams and stopped early, so it has no
    # B/N/W count.
    a0 = load("archive_stage1/ar", "default")
    a0 = a0[a0.det == "DECK"]
    row0 = {b: float(load(f"archive_stage1/{b}", "tuned").query("det == 'DECK'").f1.mean()) for b in ("usp", "native")}
    row0["ar_f1"] = float(a0[a0.kind != "null"].f1.mean())
    row0["ar_fa_max"] = float(a0[a0.kind == "null"].groupby("psi").fa_per_1000.mean().max())
    res["1, one configuration"] = row0
    lb = ("usp", "native")
    lines.append(" & ".join(["1, one configuration", fmt(row0["usp"], 3), fmt(row0["native"], 3)]
                            + [fmt(row0["ar_f1"], 3), fmt(row0["ar_fa_max"], 3), "--"]) + " \\\\")
    looks = [("2, two regimes", "DECK-v2", ""), ("3, three regimes", "DECK3", "_r2"),
             ("4, third regime reselected", "DECK-v3", ""), ("5, level corrected", "DECK-v5", ""),
             ("6, final design", "DECK", ""), ("7, rejected variant", "DECK-r7", "_r7")]
    for lab, det, suf in looks:
        row = dict(better=0, nodiff=0, worse=0)
        for b in lb:
            base = load(b, "tuned")
            src = load(b, "tuned" + suf) if suf else base
            d = src[src.det == det].assign(det="P")
            df = pd.concat([base[base.det.isin(MAIN14)], d], ignore_index=True)
            df["psi"] = df["psi"].fillna(-1.0)
            piv, ar_, fr, tests = rank_table(df, "f1", "P")
            row[b] = float(d.f1.mean())
            for c, t in tests.items():
                if t["p_holm"] < 0.05:
                    row["better" if t["wins"] > t["losses"] else "worse"] += 1
                else:
                    row["nodiff"] += 1
        a = load("ar", "default" + suf)
        a = a[a.det == det]
        row["ar_f1"] = float(a[a.kind != "null"].f1.mean())
        row["ar_fa_max"] = float(a[a.kind == "null"].groupby("psi").fa_per_1000.mean().max())
        res[lab] = row
        cells = [lab] + [fmt(row[k], 3) for k in lb + ("ar_f1", "ar_fa_max")]
        cells.append(f"{row['better']}/{row['nodiff']}/{row['worse']}")
        lines.append(("\\rowcolor{deckOurs}" if det == "DECK" else "") + " & ".join(cells) + " \\\\")
    nb = len(lb)
    head = ("\\begin{tabular}{@{}l>{\\columncolor{deckABody}}c" + ">{\\columncolor{deckBBody}}c" * (nb - 1)
            + ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}cc@{}}\n\\toprule\n"
            f" & \\multicolumn{{{nb}}}{{c}}{{F1}} & \\multicolumn{{2}}{{c}}{{AR(1)}} & \\\\\n"
            f"\\cmidrule(lr){{2-{1 + nb}}}\\cmidrule(lr){{{2 + nb}-{3 + nb}}}\n"
            "Look & Semi-synth. & Native & " + "F1 & Max FA/1k & B/N/W\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    json.dump(res, open(os.path.join(RES, out), "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def look7_table(name="tab_look7.tex", out="summary_look7_table.json"):
    """Seventh look (experiments/run_r7.sh, r7_look.py): the rejected candidate DECK-r7 against DECK on the
    development and validation streams with real drift (results/devloop: ref.jsonl, r7d_v_e1.jsonl,
    r7d_val_e1.jsonl) and on the test benchmarks (records raw/<bench>__<mode>_r7.jsonl).  p: Wilcoxon
    signed-rank test with zero differences split, as in every table.  CPU part: averages on small arrays."""
    from deck.metrics import evaluate
    dl = os.path.join(RES, "devloop")

    def dev(path, bench, det=None):
        d = {}
        for line in open(os.path.join(dl, path), encoding="utf-8"):
            r = json.loads(line)
            if r.get("bench") != bench or "error" in r or (det and r.get("det") != det):
                continue
            d[(r["stream"], r["kind"], int(r["seed"]))] = evaluate(r["alarms"], r["drifts"], r["T"], r["tol"])["f1"]
        return pd.Series(d)

    def row(lab, old, new):
        idx = old.index.intersection(new.index)
        a, b = new.loc[idx].values, old.loc[idx].values
        p = 1.0 if np.allclose(a, b) else float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
        return dict(lab=lab, n=int(len(idx)), old=float(b.mean()), new=float(a.mean()), w=int((a > b + 1e-12).sum()),
                    t=int((np.abs(a - b) <= 1e-12).sum()), l=int((a < b - 1e-12).sum()), p=p)

    cond = ["stream", "kind", "psi", "seed"]
    rows = [row("Development, real drift", dev("ref.jsonl", "devreal", "DECK"), dev("r7d_v_e1.jsonl", "devreal")),
            row("Validation, real drift", dev("ref.jsonl", "devrealv", "DECK"), dev("r7d_val_e1.jsonl", "devrealv"))]
    for lab, b, m in (("Semi-synthetic", "usp", "tuned"),
            ("Confirmation", "conf", "tuned"), ("Native", "native", "tuned"), ("AR(1) with drift", "ar", "default")):
        base, new = load(b, m), load(b, m + "_r7")
        for d in (base, new):
            d["psi"] = d["psi"].astype(float).fillna(-1.0)
        o = base[(base.det == "DECK") & (base.kind != "null")].set_index(cond).f1
        c = new[(new.det == "DECK-r7") & (new.kind != "null")].set_index(cond).f1
        rows.append(row(lab, o, c))
    lines = []
    for i, r in enumerate(rows):
        if i == 2:
            lines.append("\\midrule")
        lines.append(" & ".join([r["lab"], str(r["n"]), fmt(r["old"], 3, r["old"] > r["new"] + 5e-4),
                                 fmt(r["new"], 3, r["new"] > r["old"] + 5e-4), f"{r['w']}/{r['t']}/{r['l']}",
                                 fmt(r["p"], 3)]) + " \\\\")
    head = ("\\begin{tabular}{@{}lc>{\\columncolor{deckOurs}}c>{\\columncolor{deckBBody}}c"
            ">{\\columncolor{deckCBody}}c>{\\columncolor{deckCBody}}c@{}}\n\\toprule\n"
            "Streams & Runs & DECK & Variant & W/T/L & $p$\\\\\n\\midrule\n")
    write(name, head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    json.dump(rows, open(os.path.join(RES, out), "w"), indent=1)
    for r in rows:
        print(r)
    return rows


if __name__ == "__main__":
    what = sys.argv[1:] or ["main", "conf", "kinds", "ar", "real", "grids", "streams", "ablation", "encoder",
                            "downstream", "sens", "pilots", "pilots_rule", "pilots_null", "pilots_design",
                            "stage3", "timer", "screen", "looks", "look7", "realdep", "labelbased"]
    if "main" in what:
        main_table()
    if "conf" in what:
        main2_table()
        main_table("conf", "tuned", "tab_conf.tex")
        kind_table("conf", "tuned", "tab_kinds_conf.tex")
    if "kinds" in what:
        kind_table()
    if "ar" in what:
        ar_table()
    if "real" in what:
        real_table()
    for key, fn in [("grids", grids_table), ("streams", streams_table), ("ablation", ablation_table),
                    ("encoder", encoder_table), ("downstream", downstream_table), ("sens", sens_table),
                    ("pilots", pilot_table), ("pilots_rule", pilot_rule_table), ("pilots_null", pilot_null_table),
                    ("pilots_design", pilot_design_table), ("stage3", stage3_table), ("timer", timer_table), ("screen", screen_table), ("looks", looks_table), ("look7", look7_table), ("realdep", realdep_table), 
                    ("labelbased", labelbased_table)]:
        if key in what:
            fn()
