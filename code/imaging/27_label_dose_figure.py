"""Label-shift dose-response figure (mirror of the gamma figure).

Run:  python 27_label_dose_figure.py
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
FIGS = os.path.join(HERE, "figures")
METHODS = [("TAE", "TAE (image)", "#4C72B0", "o"), ("BBSD", "BBSD (output)", "#C44E52", "s")]
ALPHA = 0.05


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main() -> None:
    raw = json.load(open(os.path.join(OUT, "label_dose_raw.json"), encoding="utf-8"))
    preps = sorted({x["prevalence"] for x in raw})
    xs = np.arange(len(preps))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
    for ax, metric, title, ylab in (
            (ax1, "p", "(a) discrete test — detection rate", "detection rate (p<0.05)"),
            (ax2, "alarm", "(b) sequential CUSUM — alarm rate", "alarm rate")):
        for method, label, color, marker in METHODS:
            rates, lo, hi = [], [], []
            for pv in preps:
                rows = [x for x in raw if x["method"] == method and x["prevalence"] == pv]
                k = sum(1 for x in rows if (x["p"] < ALPHA if metric == "p" else x["alarm"] is not None))
                n = len(rows)
                a, b = wilson(k, n)
                rates.append(k / n)
                lo.append(max(0.0, k / n - a))
                hi.append(max(0.0, b - k / n))
            ax.errorbar(xs, rates, yerr=[lo, hi], marker=marker, ms=5, lw=1.6, capsize=3,
                        color=color, label=label)
        ax.axhline(ALPHA, ls=":", c="gray", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(["%.2f" % p for p in preps])
        ax.set_xlabel("Effusion prevalence in windows 6-10  (baseline 0.044)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("NIH ChestX-ray14 - label-prior dose-response, leakage-free arm, "
                 "shadow-calibrated (30 repeats per point)", fontsize=9)
    fig.tight_layout()
    png = os.path.join(FIGS, "fig4_label_dose.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)


if __name__ == "__main__":
    main()
