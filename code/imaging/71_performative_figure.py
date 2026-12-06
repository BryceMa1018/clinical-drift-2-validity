"""Figure for the performative experiment.

One panel per scenario family would be redundant; what matters is the 3x4 grid, so
the figure is a grouped bar chart: four monitors on the x axis, three scenarios as
bars, at the headline treatment strength.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FIGS = os.path.join(HERE, "figures", "final")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
    "grid.alpha": 0.35, "figure.dpi": 220, "savefig.dpi": 220, "savefig.bbox": "tight",
})

MONITORS = [("alarm_in", "Input\n(images)"), ("alarm_out", "Output\n(scores)"),
            ("alarm_naive", "Naive\ncalibration"), ("alarm_cf", "Counterfactual\ncalibration")]
SCEN = [("S1", "S1  labels lie, model intact", "#2F5D8A"),
        ("S2", "S2  model actually broken", "#A63A32"),
        ("S3", "S3  null", "#9A9A9A")]


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    d = json.load(open(os.path.join(OUT, "performative_raw.json"), encoding="utf-8"))
    recs = d["records"]
    q_main = max(d["qs"])

    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    width = 0.26
    for i, (scen, label, col) in enumerate(SCEN):
        vals, errs = [], []
        for key, _ in MONITORS:
            sel = [x for x in recs if x["scenario"] == scen and abs(x["q"] - q_main) < 1e-9]
            k = sum(1 for x in sel if x[key] is not None)
            n = len(sel)
            lo, hi = wilson(k, n)
            vals.append(k / n)
            errs.append([max(0.0, k / n - lo), max(0.0, hi - k / n)])
        x = np.arange(len(MONITORS)) + (i - 1) * width
        ax.bar(x, vals, width=width, color=col, label=label,
               yerr=np.array(errs).T, capsize=2,
               error_kw={"lw": 0.7, "ecolor": "#333333"})
    ax.set_xticks(np.arange(len(MONITORS)))
    ax.set_xticklabels([lab for _, lab in MONITORS])
    ax.set_ylabel("alarm rate")
    ax.set_ylim(0, 1.12)
    ax.axhline(0.05, ls=":", lw=0.8, color="#666666")
    ax.text(3.55, 0.07, "nominal 5%", fontsize=6.5, color="#666666", ha="right")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.04))
    fig.savefig(os.path.join(FIGS, "fig8_performative.png"))
    print("wrote", os.path.join(FIGS, "fig8_performative.png"))

    print("\nq=%.2f" % q_main)
    for scen, label, _ in SCEN:
        sel = [x for x in recs if x["scenario"] == scen and abs(x["q"] - q_main) < 1e-9]
        print("  %-32s " % label
              + "  ".join("%s %.0f%%" % (lab.replace(chr(10), " "),
                                         100 * np.mean([x[k] is not None for x in sel]))
                          for k, lab in MONITORS))


if __name__ == "__main__":
    main()
