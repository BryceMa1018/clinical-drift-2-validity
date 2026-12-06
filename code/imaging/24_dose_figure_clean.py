"""Dose-response figure for the leakage-free arm (shadow-calibrated).

Run:  python 24_dose_figure_clean.py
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
    raw = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    gammas = sorted({x["gamma"] for x in raw}, reverse=True)
    xs = np.arange(len(gammas))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), dpi=150)
    for method, label, color, marker in METHODS:
        for ax, metric in ((ax1, "p"), (ax2, "alarm")):
            rates, lo, hi = [], [], []
            for g in gammas:
                rows = [x for x in raw if x["method"] == method and x["gamma"] == g]
                if metric == "p":
                    k, n = sum(1 for x in rows if x["p"] < ALPHA), len(rows)
                else:
                    k, n = sum(1 for x in rows if x["alarm"] is not None), len(rows)
                a, b = wilson(k, n)
                rates.append(k / n)
                lo.append(k / n - a)
                hi.append(b - k / n)
            ax.errorbar(xs, rates, yerr=[lo, hi], marker=marker, ms=5, lw=1.6, capsize=3,
                        color=color, label=label)

    for ax, title, ylab in ((ax1, "(a) discrete test — detection rate", "detection rate (p<0.05)"),
                            (ax2, "(b) sequential CUSUM — alarm rate", "alarm rate")):
        ax.axhline(ALPHA, ls=":", c="gray", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{g:.2f}" for g in gammas], fontsize=7.5)
        ax.set_xlabel("gamma  (1.00 = no drift, smaller = stronger)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle("NIH ChestX-ray14 - acquisition dose-response, leakage-free arm, "
                 "shadow-calibrated (30 repeats per point)", fontsize=9)
    fig.tight_layout()
    png = os.path.join(FIGS, "dose_response_clean.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)

    for method, label, _, _ in METHODS:
        kern = []
        for g in gammas:
            rows = [x for x in raw if x["method"] == method and x["gamma"] == g]
            kern.append(np.mean([x["p"] < ALPHA for x in rows]))
        # interpolate the 50% point
        half = None
        for i in range(len(kern) - 1):
            if kern[i] < 0.5 <= kern[i + 1]:
                half = gammas[i] + (0.5 - kern[i]) / (kern[i + 1] - kern[i]) * (gammas[i + 1] - gammas[i])
                break
        print("%-5s 50%% detection at gamma ≈ %s" % (method, "-" if half is None else "%.3f" % half))


if __name__ == "__main__":
    main()
