"""Export the complete set of LaTeX tables from the stored records.

Tables produced:
    tab:detection    detection / false-alarm rates, NIH, 100 replications
    tab:dose         gamma dose-response, NIH
    tab:labeldose    label-prior dose-response, NIH
    tab:samplesize   sample-size sensitivity, NIH
    tab:baseline     MMD vs a classifier two-sample test
    tab:chexpert     gamma dose-response replicated at CheXpert

Run:  python 37_export_all_tables.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
TEX = os.path.join(HERE, "tables")
ALPHA = 0.05

NAMES = {
    "strong": r"Acquisition, strong ($\gamma$=0.70)",
    "mild": r"Acquisition, mild ($\gamma$=0.90)",
    "label": r"Label prior 4.4\% $\rightarrow$ 25\%",
    "null": r"Null stream (false alarm)",
}


def alarms(src, method, regime):
    """Records come in two shapes: flat (method, regime, ...) and nested per regime."""
    rows = [x for x in src if x["method"] == method]
    if not rows:
        return 0, 0
    if "regime" in rows[0]:
        sel = [x for x in rows if x["regime"] == regime]
    else:
        sel = [x for x in rows if regime in x]
        return sum(1 for x in sel if x[regime]["alarm"] is not None), len(sel)
    return sum(1 for x in sel if x["alarm"] is not None), len(sel)


def pct(k, n):
    return f"{100 * k / n:.0f}\\%"


def fmt_p(p):
    if p >= 0.999:
        return r"$1.0$"
    return f"${p:.1e}$".replace("e-0", "e-").replace("e+0", "e")


def main() -> None:
    os.makedirs(TEX, exist_ok=True)
    rep = json.load(open(os.path.join(OUT, "repeats_shadow_raw.json"), encoding="utf-8"))
    dose = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    lab = json.load(open(os.path.join(OUT, "label_dose_raw.json"), encoding="utf-8"))
    ss = json.load(open(os.path.join(OUT, "sample_size_raw.json"), encoding="utf-8"))
    c2 = json.load(open(os.path.join(OUT, "c2st_raw.json"), encoding="utf-8"))
    chx = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["records"]

    L = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Detection and false-alarm rates on NIH ChestX-ray14 over 100 "
        r"replications (ImageNet backbone, shadow-calibrated, 10 windows $\times$ 150 "
        r"images, $\alpha=0.05$). The last column is a two-sided Fisher exact test "
        r"between TAE and BBSD.}",
        r"\label{tab:detection}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"Drift & TAE & BBSD & TAE+BBSD & $p$ (TAE vs BBSD) \\", r"\midrule",
        r"\multicolumn{5}{l}{\emph{One-shot permutation test}} \\",
    ]
    for regime in ["strong", "mild", "label"]:
        cells = []
        for m in ["TAE", "BBSD", "JOINT"]:
            rows = [x for x in rep if x["method"] == m and x["regime"] == regime]
            cells.append(pct(sum(1 for x in rows if x["p"] is not None and x["p"] < ALPHA), len(rows)))
        a = [x for x in rep if x["method"] == "TAE" and x["regime"] == regime]
        b = [x for x in rep if x["method"] == "BBSD" and x["regime"] == regime]
        ka = sum(1 for x in a if x["p"] is not None and x["p"] < ALPHA)
        kb = sum(1 for x in b if x["p"] is not None and x["p"] < ALPHA)
        p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
        L.append(f"{NAMES[regime]} & " + " & ".join(cells) + " & " + fmt_p(p) + r" \\")
    cells = []
    for m in ["TAE", "BBSD", "JOINT"]:
        rows = [x for x in rep if x["method"] == m and x["regime"] == "null"]
        cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
    L.append(f"{NAMES['null']} & " + " & ".join(cells) + r" & -- \\")

    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{Sequential monitoring (CUSUM alarm rate)}} \\"]
    for regime in ["strong", "mild", "label"]:
        cells = []
        for m in ["TAE", "BBSD", "JOINT"]:
            rows = [x for x in rep if x["method"] == m and x["regime"] == regime]
            cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
        a = [x for x in rep if x["method"] == "TAE" and x["regime"] == regime]
        b = [x for x in rep if x["method"] == "BBSD" and x["regime"] == regime]
        ka = sum(1 for x in a if x["alarm"] is not None)
        kb = sum(1 for x in b if x["alarm"] is not None)
        p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
        L.append(f"{NAMES[regime]} & " + " & ".join(cells) + " & " + fmt_p(p) + r" \\")
    cells = []
    for m in ["TAE", "BBSD", "JOINT"]:
        rows = [x for x in rep if x["method"] == m and x["regime"] == "null"]
        cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
    L.append(f"{NAMES['null']} & " + " & ".join(cells) + r" & -- \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- gamma dose (NIH)
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Acquisition dose-response on NIH (30 replications per level). "
          r"50\% detection at $\gamma$=0.922 (TAE) and 0.900 (BBSD) on the alarm metric.}",
          r"\label{tab:dose}", r"\begin{tabular}{lcccc}", r"\toprule",
          r"$\gamma$ & TAE detect & TAE alarm & BBSD detect & BBSD alarm \\", r"\midrule"]
    for g in sorted({x["gamma"] for x in dose}, reverse=True):
        cells = []
        for m in ["TAE", "BBSD"]:
            rows = [x for x in dose if x["method"] == m and x["gamma"] == g]
            cells.append(pct(sum(1 for x in rows if x["p"] < ALPHA), len(rows)))
            cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
        L.append(f"{g:.2f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- label dose
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Label-prior dose-response on NIH (30 replications per level). Pixels are "
          r"untouched; only the patient mix changes.}",
          r"\label{tab:labeldose}", r"\begin{tabular}{lcccc}", r"\toprule",
          r"Prevalence & TAE detect & TAE alarm & BBSD detect & BBSD alarm \\", r"\midrule"]
    for pv in sorted({x["prevalence"] for x in lab}):
        cells = []
        for m in ["TAE", "BBSD"]:
            rows = [x for x in lab if x["method"] == m and abs(x["prevalence"] - pv) < 1e-9]
            cells.append(pct(sum(1 for x in rows if x["p"] < ALPHA), len(rows)))
            cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
        L.append(f"{pv:.2f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- sample size
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Sample-size sensitivity on NIH (30 replications per configuration). "
          r"Alarm rates on the mild acquisition drift, the label-prior drift, and a "
          r"drift-free stream.}",
          r"\label{tab:samplesize}", r"\begin{tabular}{lccccc}", r"\toprule",
          r"Configuration & Images & TAE acq & TAE label & BBSD acq & BBSD label \\", r"\midrule"]
    seen = []
    for x in ss:
        if x["config"] in seen:
            continue
        seen.append(x["config"])
        rows_all = [y for y in ss if y["config"] == x["config"]]
        cells = [pct(sum(1 for y in rows_all if y["method"] == m and y[k]), 
                     len([y for y in rows_all if y["method"] == m]))
                 for k, m in (("acq", "TAE"), ("label", "TAE"), ("acq", "BBSD"), ("label", "BBSD"))]
        L.append(f"{x['config']} & {x['total']} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- baseline
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Kernel MMD against a classifier two-sample test (C2ST), same data, "
          r"windows, shadow and threshold rule (30 replications).}",
          r"\label{tab:baseline}", r"\begin{tabular}{llcccc}", r"\toprule",
          r"Statistic & Channel & Strong & Mild & Label prior & FPR \\", r"\midrule"]
    for stat, src in (("C2ST", c2), ("MMD", rep)):
        for m in ["TAE", "BBSD"]:
            cells = [pct(*alarms(src, m, r)) for r in ("strong", "mild", "label", "null")]
            L.append(f"{stat} & {m} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- chexpert
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Acquisition dose-response replicated on CheXpert (6,000 frontal studies; "
          r"reference, shadow and monitoring redrawn per replication; 30 replications).}",
          r"\label{tab:chexpert}", r"\begin{tabular}{lcccc}", r"\toprule",
          r"$\gamma$ & TAE detect & TAE alarm & BBSD detect & BBSD alarm \\", r"\midrule"]
    for g in sorted({x["gamma"] for x in chx}, reverse=True):
        cells = []
        for m in ["TAE", "BBSD"]:
            rows = [x for x in chx if x["method"] == m and x["gamma"] == g]
            cells.append(pct(sum(1 for x in rows if x["p"] < ALPHA), len(rows)))
            cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
        L.append(f"{g:.2f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- operator sweep: distance vs harm
    ops = json.load(open(os.path.join(OUT, "operator_harm.json"), encoding="utf-8"))
    ch = json.load(open(os.path.join(OUT, "cross_site_harm.json"), encoding="utf-8"))
    cx = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["cross_site"]
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Drift distance does not rank harm. Every shift is applied to the same "
          r"3,000 images, so the AUROC change is measured on identical patients. "
          r"The gamma levels and the four operators are 100\% detectable; the question is "
          r"what they cost.}",
          r"\label{tab:harm}", r"\begin{tabular}{lccc}", r"\toprule",
          r"Shift & MMD$^2$ (TAE) & MMD$^2$ (BBSD) & $\Delta$ macro AUROC \\", r"\midrule"]
    op_h = {r["operator"]: r for r in ops["records"] if r["method"] == "TAE"}
    op_b = {r["operator"]: r for r in ops["records"] if r["method"] == "BBSD"}
    for op in ["jpeg", "down", "blur", "noise"]:
        L.append("%s & %.4f & %.4f & %+.4f \\\\"
                 % (op, op_h[op]["mmd2"], op_b[op]["mmd2"], op_h[op]["delta_macro"]))
    L.append("CheXpert (cross-site) & %.4f & %.4f & %+.4f \\\\"
             % (cx["TAE"]["mmd2"], cx["BBSD"]["mmd2"],
                ch["macro_chexpert"] - ch["macro_nih"]))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    path = os.path.join(TEX, "tables.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", path, "with", sum(1 for l in L if l.startswith(r"\begin{table}")), "tables")


if __name__ == "__main__":
    main()
