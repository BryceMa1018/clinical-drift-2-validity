"""Export the headline tables as LaTeX, straight from the stored records.

Run:  python 28_export_tables.py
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


def rate(records, method, regime, key="p"):
    rows = [x for x in records if x["method"] == method and x["regime"] == regime]
    if key == "p":
        k = sum(1 for x in rows if x["p"] is not None and x["p"] < ALPHA)
    else:
        k = sum(1 for x in rows if x["alarm"] is not None)
    return k, len(rows)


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

    L = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Detection and false-alarm rates over 100 replications "
        r"(ImageNet backbone, shadow-calibrated, 10 windows $\times$ 150 images, "
        r"$\alpha=0.05$). The last column is a two-sided Fisher exact test between "
        r"TAE and BBSD.}",
        r"\label{tab:detection}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Drift & TAE & BBSD & TAE+BBSD & $p$ (TAE vs BBSD) \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\emph{One-shot permutation test}} \\",
    ]
    for regime in ["strong", "mild", "label"]:
        cells = [pct(*rate(rep, m, regime, "p")) for m in ["TAE", "BBSD", "JOINT"]]
        a = rate(rep, "TAE", regime, "p")
        b = rate(rep, "BBSD", regime, "p")
        p = fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1]
        L.append(f"{NAMES[regime]} & " + " & ".join(cells) + " & " + fmt_p(p) + r" \\")
    cells = [pct(*rate(rep, m, "null", "alarm")) for m in ["TAE", "BBSD", "JOINT"]]
    L.append(f"{NAMES['null']} & " + " & ".join(cells) + r" & -- \\")

    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{Sequential monitoring (CUSUM alarm rate)}} \\"]
    for regime in ["strong", "mild", "label"]:
        cells = [pct(*rate(rep, m, regime, "alarm")) for m in ["TAE", "BBSD", "JOINT"]]
        a = rate(rep, "TAE", regime, "alarm")
        b = rate(rep, "BBSD", regime, "alarm")
        p = fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1]
        L.append(f"{NAMES[regime]} & " + " & ".join(cells) + " & " + fmt_p(p) + r" \\")
    cells = [pct(*rate(rep, m, "null", "alarm")) for m in ["TAE", "BBSD", "JOINT"]]
    L.append(f"{NAMES['null']} & " + " & ".join(cells) + r" & -- \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- dose tables
    for title, label, src, xlabel, xfmt, levels in [
        (r"Dose-response for acquisition drift (30 replications per level). "
         r"50\% detection at $\gamma$=0.917 (TAE) and $\gamma$=0.886 (BBSD).",
         "tab:dose", dose, r"$\gamma$", lambda v: f"{v:.2f}",
         sorted({x["gamma"] for x in dose}, reverse=True)),
        (r"Label-prior dose-response (30 replications per level). Pixels are untouched; "
         r"only the composition of the patient mix changes.",
         "tab:labeldose", lab, r"Prevalence", lambda v: f"{v:.2f}",
         sorted({x["prevalence"] for x in lab})),
    ]:
        key = "gamma" if src is dose else "prevalence"
        L += [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{title}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            f"{xlabel} & TAE detect & TAE alarm & BBSD detect & BBSD alarm \\\\",
            r"\midrule",
        ]
        for lv in levels:
            cells = []
            for m in ["TAE", "BBSD"]:
                rows = [x for x in src if x["method"] == m and abs(x[key] - lv) < 1e-9]
                cells.append(pct(sum(1 for x in rows if x["p"] < ALPHA), len(rows)))
                cells.append(pct(sum(1 for x in rows if x["alarm"] is not None), len(rows)))
            L.append(f"{xfmt(lv)} & " + " & ".join(cells) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    path = os.path.join(TEX, "tables.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", path)
    print("\n".join(L[:26]))


if __name__ == "__main__":
    main()
