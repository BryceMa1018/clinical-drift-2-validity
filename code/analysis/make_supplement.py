"""Generate the supplementary tables as LaTeX snippets.

Every table is emitted from the file that owns the numbers: the sepsis CSVs in
analysis/out, or the imaging RESULTS_*.md files in D:\\image_data_mjb\\nih_drift.
Writes analysis/out/tables/tab_s*.tex, which paper_jbi/supplement.tex inputs.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
TAB = os.path.join(OUT, "tables")
NIH = r"D:\image_data_mjb\nih_drift"
os.makedirs(TAB, exist_ok=True)


# ----------------------------------------------------------------- helpers
def md_table(path, header_contains):
    lines = [l.strip() for l in open(path, encoding="utf-8").read().split("\n")]
    for i, l in enumerate(lines):
        if not l.startswith("|"):
            continue
        cells = [c.strip() for c in l.strip("|").split("|")]
        if all(any(t.lower() in c.lower() for c in cells) for t in header_contains):
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip("|").split("|")])
                j += 1
            return cells, rows
    raise ValueError(f"no table with {header_contains}")


def num(s):
    s = str(s).replace("**", "").replace("−", "-").replace("+", "")
    m = re.search(r"-?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan


def f(x, nd=3, dash="---"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return dash
    return f"{x:.{nd}f}"


def cell(x, nd=3):
    s = f(x, nd)
    return f"${s}$" if s != "---" else "---"


def ci_cell(lo, hi, nd=3):
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "---"
    return f"$[{lo:.{nd}f},\\,{hi:.{nd}f}]$"


def bold_if_sig(lo, hi, text):
    return f"\\textbf{{{text}}}" if np.isfinite(lo) and np.isfinite(hi) and (hi < 0 or lo > 0) else text


def emit(name, body):
    path = os.path.join(TAB, name + ".tex")
    open(path, "w", encoding="utf-8").write(body)
    print("wrote", name + ".tex")


def table(name, label, caption, colspec, header, rows, size="\\small"):
    lines = [f"\\begin{{table}}[htbp]", "\\centering", size,
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        if r == "MID":
            lines.append("\\midrule")
        else:
            lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    emit(name, "\n".join(lines))


# --------------------------------------------------------------- S1
def s01():
    A = pd.read_csv(os.path.join(OUT, "A_cohort.csv"))
    rows = []
    for _, r in A.iterrows():
        rows.append([r["role"], r["era"], f"{int(r['stays']):,}".replace(",", "{,}"),
                     f"{int(r['n']):,}".replace(",", "{,}"),
                     f"{int(r['positives']):,}".replace(",", "{,}"),
                     f(r["prevalence"], 4), f(r["auroc"], 4), f(r["auprc"], 4),
                     f(r["lift"], 3), f(r["mean_pred"], 4)])
    table("tab_s01", "tab:s01",
          "Sepsis arm: cohorts and frozen-model performance. \\emph{Evaluable} hours are "
          "those for which the label is defined. The scores are uncalibrated by construction, "
          "which is why mean predicted risk exceeds prevalence by a factor of four to six.",
          "llrrrrrrrr",
          ["role", "era", "stays", "eval.\\ h", "pos.\\ h", "prev.", "AUROC", "AUPRC",
           "lift", "mean $\\hat p$"],
          rows)


def s02():
    _, rows = md_table(os.path.join(NIH, "RESULTS_MODEL_STRENGTH.md"),
                       ["finding", "positives"])
    out = []
    for r in rows:
        out.append([r[0].replace("_", "\\_"), r[1], f(num(r[2]), 3), f(num(r[3]), 3)])
    table("tab_s02", "tab:s02",
          "Imaging arm: per-finding AUROC for the two backbones, on the 3{,}000-image test "
          "split. The leakage-free ImageNet ResNet-18 is the arm used throughout; the "
          "CXR-pretrained DenseNet-121 is reported because it is stronger and is used in the "
          "sensitivity analysis of the acquisition ladder.",
          "lrrr", ["finding", "positives", "ImageNet (frozen)", "CXR-pretrained"], out)


# --------------------------------------------------------------- S3
def s03():
    _, rows = md_table(os.path.join(NIH, "RESULTS_HARM_CROSS_SITE.md"),
                       ["finding", "NIH", "CheXpert"])
    out = []
    for r in rows:
        d = num(r[3])
        out.append([r[0].replace("_", "\\_"), f(num(r[1]), 4), f(num(r[2]), 4),
                    cell(d, 4)])
    out.append("MID")
    _, br = md_table(os.path.join(NIH, "RESULTS_BOOTSTRAP.md"), ["shift", "delta"])
    for r in br:
        if "CheXpert" in r[0]:
            lo, hi = [num(x) for x in re.findall(r"-?\d+\.?\d*", r[2])]
            out.append(["\\multicolumn{3}{l}{macro, paired bootstrap}",
                        bold_if_sig(lo, hi, cell(num(r[1]), 4)) + " " + ci_cell(lo, hi)])
    table("tab_s03", "tab:s03",
          "Imaging arm: the cross-site comparison. A probe trained on NIH is applied "
          "unchanged to CheXpert. The last row is the paired patient-level bootstrap "
          "estimate used in the main text; the raw difference of macro AUROCs is larger "
          "($-0.161$) because it is not paired and weights the findings differently.",
          "lrrr", ["finding", "NIH AUROC", "CheXpert AUROC", "$\\Delta$"], out,
          size="\\footnotesize")


# --------------------------------------------------------------- S4
def s04():
    _, rows = md_table(os.path.join(NIH, "RESULTS_SPC_EXPERIMENT.md"),
                       ["channel", "alpha", "h analytic"])
    _, rows2 = md_table(os.path.join(NIH, "RESULTS_SPC_EXPERIMENT.md"),
                        ["channel", "source", "FPR"])
    out = [[r[0], r[1], f"{num(r[2]):.1f}\\%", f(num(r[3]), 3), f"{num(r[4]):.2f}\\%"]
           for r in rows]
    out.append("MID")
    for r in rows2:
        out.append([r[0], "bootstrap $q_{99}$", "---", f(num(r[2]), 3),
                    f"{r[3].replace('%', '')}\\%"])
    table("tab_s04", "tab:s04",
          "Imaging arm: the exact CUSUM limit versus the bootstrap quantile. The analytic rows "
          "solve the CUSUM integral equation (Brook and Evans, 1972) for a per-observation "
          "tail probability $\\alpha$; the implied column reports the per-period alarm "
          "probability that follows from it. The bootstrap rows calibrate the same stream "
          "directly on its null, at a per-period target of 1\\%. The matched comparison is "
          "$\\alpha=0.001$ against the $q_{99}$ row: the limits are 4.93 versus 4.87 (input) "
          "and 5.87 versus 6.17 (output), with realised false-alarm rates within Monte-Carlo "
          "error of the nominal 1\\%. The failure mode is the level convention, not the "
          "approximation.",
          "lcrrr", ["channel", "$\\alpha$ (per obs)", "implied P(alarm)",
                    "$h$", "FPR achieved"], out)


def s05():
    _, rows = md_table(os.path.join(NIH, "RESULTS_SPC_EXPERIMENT.md"),
                       ["channel", "k", "acquisition"])
    out = [[r[0], r[1], r[2].replace("%", "\\%"), r[3].replace("%", "\\%")]
           for r in rows]
    table("tab_s05", "tab:s05",
          "Imaging arm: sensitivity to the CUSUM allowance $k$. Alarm rates over 30 "
          "replications. The choice of $k$ moves individual rates by a few points and does "
          "not change the complementarity conclusion.",
          "lccc", ["channel", "$k$", "acquisition", "label prior 25\\%"], out)


def s06():
    pair = {"TAE": "TAE", "BBSD": "BBSD", "JOINT": "JOINT"}
    def null_fpr(fn):
        _, rows = md_table(os.path.join(NIH, fn), ["method", "regime"])
        out = {}
        for r in rows:
            if "null" in r[1]:
                out[r[0]] = r[3].replace("%", "").replace(" (false alarm)", "")
        return out
    ref_in = null_fpr("RESULTS_REPEATS.md")
    ref_xrv = null_fpr("RESULTS_REPEATS_xrv.md")
    sh = null_fpr("RESULTS_REPEATS_SHADOW.md")
    out = []
    for ch in ("TAE", "BBSD", "JOINT"):
        out.append([ch, ref_in.get(ch, "---") + "\\%", ref_xrv.get(ch, "---") + "\\%",
                    sh.get(ch, "---") + "\\%"])
    table("tab_s06", "tab:s06",
          "Imaging arm: what the calibration source costs. Per-stream false-alarm rate on a "
          "drift-free stream, under three calibration schemes. Calibrating on the reference "
          "split (the obvious implementation) concentrates the error on the output channel, "
          "whose statistic is the most skewed.",
          "lccc",
          ["channel", "reference split (ImageNet)", "reference split (CXR)",
           "disjoint shadow"],
          out)


# --------------------------------------------------------------- S7-S8
def s07():
    E = pd.read_csv(os.path.join(OUT, "E_inference_unit.csv"))
    rate = {c: float((E[c] <= 0.05).mean()) for c in ("patient", "admission", "hour")}
    out = [["patient", "one row per admission", f"{rate['patient']:.2f}"],
           ["admission", "one row per admission", f"{rate['admission']:.2f}"],
           ["patient-hour", "every hourly row independent", f"\\textbf{{{rate['hour']:.2f}}}"]]
    table("tab_s07", "tab:s07",
          "Sepsis arm: the unit of inference. Forty random subject-level splits of the "
          "control era; both halves are drawn from one distribution, so every rejection is a "
          "false alarm. The row-level test rejects in every draw.",
          "llr", ["permutation unit", "design", "false-alarm rate at $\\alpha=0.05$"], out)


def s08():
    F = pd.read_csv(os.path.join(OUT, "F_size.csv"))
    S = pd.read_csv(os.path.join(OUT, "J_size_output_summary.csv"))
    out = []
    for c in ("static", "dynamic"):
        out.append([f"C{'0' if c == 'static' else '1'} {c}", "100", f"{float((F[c] <= 0.05).mean()):.2f}"])
    out.append(["C3 output", "100", f"{float((F['output'] <= 0.05).mean()):.2f}"])
    out.append(["C3 output", "500", f"{float(S['rate'].iloc[0]):.3f} "
                                    f"{ci_cell(S['wilson_lo'].iloc[0], S['wilson_hi'].iloc[0], 3)}"])
    table("tab_s08", "tab:s08",
          "Sepsis arm: size calibration on true nulls. A 100-split estimate of 0.11 for the "
          "output channel prompted a 500-split re-run, which returned it to nominal; the "
          "first estimate was Monte Carlo noise.",
          "llc", ["channel", "splits", "false-alarm rate"], out)


def s09():
    C = pd.read_csv(os.path.join(OUT, "C_variables.csv")).head(12)
    out = []
    for _, r in C.iterrows():
        padj = f(r["p_adjusted"], 4)
        out.append([r["feature"].replace("_", "\\_"), f(r["statistic"], 5),
                    f(r["p_value"], 4), f"\\textbf{{{padj}}}" if r["p_adjusted"] <= 0.05 else padj,
                    str(int(r["rank"]))])
    table("tab_s09", "tab:s09",
          "Sepsis arm: per-variable contribution to the 2017--19 drift. Step-down max-$T$ "
          "over 52 marginal tests, 400 permutations; family-wise global $p=0.0224$. Two "
          "variables survive correction.",
          "lrrrr", ["variable", "$\\mmd^2$", "$p$", "$p_{\\text{adj}}$", "rank"], out)


def s10():
    W = pd.read_csv(os.path.join(OUT, "C_windows.csv"))
    out = []
    for _, r in W.iterrows():
        out.append([f"{r['t_start']:.0f}--{r['t_end']:.0f} h", f(r["statistic"], 5),
                    f(r["p_value"], 4), f(r["p_adjusted"], 4)])
    table("tab_s10", "tab:s10",
          "Sepsis arm: hour-band contribution to the same drift.",
          "lrrr", ["band", "$\\mmd^2$", "$p$", "$p_{\\text{adj}}$"], out)


# --------------------------------------------------------------- S8
def s11():
    frames = []
    for fn in ("P_probe_harm.csv", "P_probe_harm2.csv", "P_probe_harm3.csv",
               "P_probe_harm4.csv"):
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            d = pd.read_csv(p)
            rnd = re.search(r"harm(\d*)\.csv", fn).group(1) or "1"
            frames.append(d[["shift", "d_auroc", "lo", "hi"]].assign(source=rnd))
    P = pd.concat(frames, ignore_index=True)
    P = P[~P["shift"].isin(["none", "traj_shuffle"])]
    out = []
    for _, r in P.iterrows():
        d = cell(r["d_auroc"], 4)
        out.append([r["shift"].replace("_", "\\_"), bold_if_sig(r["lo"], r["hi"], d),
                    ci_cell(r["lo"], r["hi"], 4), r["source"]])
    table("tab_s11", "tab:s11",
          "Sepsis arm: every perturbation tried, in the order the four probe rounds ran. "
          "The last column is the probe round. Intervals are paired patient-level bootstraps "
          "on 300 staged admissions (probes 1--2) or the full second half (probes 3--4), so "
          "the widths differ; only the sign and significance are comparable across rows.",
          "lcrl", ["perturbation", "$\\Delta$AUROC", "95\\% CI", "round"], out,
          size="\\footnotesize")


def s12():
    I = pd.read_csv(os.path.join(OUT, "I_injection.csv"))
    D = pd.read_csv(os.path.join(OUT, "I_distance.csv"))
    M = I.merge(D.drop(columns=["kind", "level"]), on="shift", how="left")
    out = []
    for _, r in M.iterrows():
        d = cell(r["d_auroc"], 4)
        out.append([r["shift"].replace("_", "\\_"), bold_if_sig(r["d_lo"], r["d_hi"], d),
                    ci_cell(r["d_lo"], r["d_hi"], 3), f(r["auprc"], 3),
                    f(r["dynamic_mmd2"], 5),
                    f"{r['static_detect']:.2f}", f"{r['dynamic_detect']:.2f}",
                    f"{r['hidden_detect']:.2f}", f"{r['output_detect']:.2f}"])
    table("tab_s12", "tab:s12",
          "Sepsis arm: the replicated injection panel. Harm is paired on the whole second "
          "half (901 admissions, 29{,}595 evaluable hours); detection is the share of 20 "
          "independent 500-versus-500 draws with $p\\le0.05$.",
          "lccrrcccc", ["shift", "$\\Delta$AUROC", "95\\% CI", "AUPRC",
                        "C1 $\\mmd^2$", "C0", "C1", "C2", "C3"], out,
          size="\\scriptsize")


def s13():
    G = pd.read_csv(os.path.join(OUT, "G_prevalence.csv"))
    out = []
    for _, r in G.iterrows():
        out.append([r["target"], f(r["auprc_ref"], 4), f(r["auprc_tgt"], 4),
                    f(r["prev_ref"], 4), f(r["prev_tgt"], 4),
                    f(r["lift_ref"], 2), f(r["lift_tgt"], 2),
                    f"{100*r['log_share_prevalence']:.1f}\\%",
                    f"{100*r['log_share_lift']:.1f}\\%"])
    table("tab_s13", "tab:s13",
          "Sepsis arm: decomposition of the AUPRC change. "
          "$\\auprc=\\mathrm{lift}\\times\\mathrm{prevalence}$; the shares are the "
          "contributions of each factor to the log ratio.",
          "lrrrrrrcc",
          ["target", "AUPRC ref", "AUPRC tgt", "prev.\\ ref", "prev.\\ tgt",
           "lift ref", "lift tgt", "prev.\\ share", "lift share"], out,
          size="\\footnotesize")


def s14():
    K = pd.read_csv(os.path.join(OUT, "K_sequential.csv"))
    out = []
    for _, r in K.iterrows():
        out.append([r["stream"].replace("_", "\\_"), r["channel"], f(r["h"], 2),
                    f(r["false_alarm_rate"], 3), f(r["detect_rate"], 3),
                    f"{r['delay_median']:.1f}", f"{r['delay_p90']:.1f}"])
    table("tab_s14", "tab:s14",
          "Sepsis arm: sequential monitoring. Threshold calibrated on a control-only shadow "
          "stream; \\emph{delay} is the number of 100-admission batches after the change "
          "point until the first alarm, out of seven post-change batches.",
          "llccccc", ["stream", "channel", "$h$", "false alarms", "detect rate",
                      "median delay", "90th pct"], out)


def s15():
    L = pd.read_csv(os.path.join(OUT, "L_samplesize.csv"))
    piv = L.pivot_table(index=["shift", "n"], columns="channel", values="detect").reset_index()
    out = []
    for _, r in piv.iterrows():
        out.append([r["shift"].replace("_", "\\_"), str(int(r["n"])),
                    f"{r['static']:.2f}", f"{r['dynamic']:.2f}", f"{r['output']:.2f}"])
    table("tab_s15", "tab:s15",
          "Sepsis arm: detection rate against admissions per side, dynamic reference fixed at "
          "200 subjects. Twenty draws per cell, $p\\le0.05$.",
          "lrrrr", ["shift", "$n$", "C0", "C1", "C3"], out, size="\\footnotesize")


def s16():
    M = pd.read_csv(os.path.join(OUT, "M_quadratic.csv"))
    piv = M.pivot_table(index="shift", columns="feature_map", values=["detect", "mmd2"])
    out = []
    for shift in piv.index:
        row = [shift.replace("_", "\\_")]
        for mp in ("linear", "quadratic", "both"):
            row.append(f"{piv.loc[shift, ('detect', mp)]:.2f}")
        for mp in ("linear", "quadratic", "both"):
            row.append(f"{piv.loc[shift, ('mmd2', mp)]:.5f}")
        out.append(row)
    table("tab_s16", "tab:s16",
          "Sepsis arm: linear versus quadratic feature maps, on 12 standardised principal "
          "components of the dynamic channel (50\\% of the variance). Eight draws of 600 per "
          "side. The quadratic map is never better and is much worse on the shifts that "
          "matter.",
          "lcccccc", ["shift", "lin.", "quad.", "both", "$\\mmd^2$ lin.",
                      "$\\mmd^2$ quad.", "$\\mmd^2$ both"], out)


def s17():
    H = pd.read_csv(os.path.join(OUT, "H_robustness.csv"))
    piv = H.pivot_table(index="config", columns="target", values="mmd2")
    base = {t: float(piv.loc["window=24", t]) for t in piv.columns}
    LABELS = {"window=12": "$T^*=12$ h", "window=24": "$T^*=24$ h",
              "window=48": "$T^*=48$ h", "coverage^0": "coverage exponent 0",
              "coverage^2": "coverage exponent 2", "coverage^4": "coverage exponent 4"}
    out = []
    for cfg in ["window=12", "window=24", "window=48",
                "coverage^0", "coverage^2", "coverage^4"]:
        row = [LABELS[cfg]]
        for t in ("test1", "test2"):
            v = float(piv.loc[cfg, t])
            row.append(f"{v:.5f} ({v/base[t]:.2f}$\\times$)")
        out.append(row)
    table("tab_s17", "tab:s17",
          "Robustness of the natural-drift distance to the window and the coverage exponent, "
          "both target eras. One 600-versus-600 draw per era; the parenthesised value is the "
          "ratio to the $T^*=24$ h configuration. The absolute $\\mmd^2$ depends on the draw "
          "because the bandwidth is estimated on the pooled sample; the pattern does not.",
          "lcc", ["configuration", "2017--19", "2020--22"], out)


def main():
    s01(); s02(); s03(); s04(); s05(); s06(); s07(); s08()
    s09(); s10(); s11(); s12(); s13(); s14(); s15(); s16(); s17()


if __name__ == "__main__":
    main()
