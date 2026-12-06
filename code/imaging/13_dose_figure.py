"""Dose-response figure — detection rate (threshold view) and MMD^2 (signal view).

Run:  python 13_dose_figure.py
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
METHODS = [("TAE", "TAE (image)", "#4C72B0", "o"), ("BBSD", "BBSD (output)", "#C44E52", "s"),
           ("JOINT", "TAE+BBSD", "#8172B2", "^")]
ALPHA = 0.05


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main() -> None:
    raw = json.load(open(os.path.join(OUT, "dose_response_raw.json"), encoding="utf-8"))
    gammas = sorted({x["gamma"] for x in raw}, reverse=True)
    xs = np.arange(len(gammas))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), dpi=150)

    # ---- (a) detection rate
    for method, label, color, marker in METHODS:
        rates, err = [], [[], []]
        for g in gammas:
            rows = [x for x in raw if x["method"] == method and x["gamma"] == g]
            k, n = sum(1 for x in rows if x["p"] < ALPHA), len(rows)
            lo, hi = wilson(k, n)
            rates.append(k / n)
            err[0].append(k / n - lo)
            err[1].append(hi - k / n)
        ax1.errorbar(xs, rates, yerr=err, marker=marker, ms=5, lw=1.6, capsize=3,
                     color=color, label=label)
    ax1.axhline(ALPHA, ls=":", c="gray", lw=1)
    ax1.text(0.02, ALPHA + 0.02, "nominal 5%", fontsize=7, color="gray",
             transform=ax1.get_yaxis_transform())
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{g:.2f}" for g in gammas])
    ax1.set_xlabel("gamma  (1.00 = no drift, smaller = stronger)")
    ax1.set_ylabel("detection rate (p < 0.05)")
    ax1.set_ylim(-0.03, 1.08)
    ax1.set_title("(a) detection rate — the threshold view", fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower right")

    # ---- (b) mean MMD^2, log scale
    for method, label, color, marker in METHODS:
        means = [np.mean([x["mmd2"] for x in raw
                          if x["method"] == method and x["gamma"] == g]) for g in gammas]
        sds = [np.std([x["mmd2"] for x in raw
                       if x["method"] == method and x["gamma"] == g], ddof=1) for g in gammas]
        ax2.errorbar(xs, means, yerr=sds, marker=marker, ms=5, lw=1.6, capsize=3,
                     color=color, label=label)
    null_mean = np.mean([x["mmd2"] for x in raw if x["method"] == "TAE" and x["gamma"] == 1.0])
    null_sd = np.std([x["mmd2"] for x in raw if x["method"] == "TAE" and x["gamma"] == 1.0], ddof=1)
    ax2.axhspan(null_mean - 2 * null_sd, null_mean + 2 * null_sd, color="gray", alpha=0.18,
                label="null band (±2sd at gamma=1)")
    ax2.set_yscale("symlog", linthresh=1e-4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{g:.2f}" for g in gammas])
    ax2.set_xlabel("gamma  (1.00 = no drift, smaller = stronger)")
    ax2.set_ylabel("discrete MMD$^2$")
    ax2.set_title("(b) effect size — the signal view", fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Dose-response, 10 windows x 300 images, drift from window 6, 10 repeats per point",
                 fontsize=9.5)
    fig.tight_layout()
    png = os.path.join(FIGS, "dose_response.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)


if __name__ == "__main__":
    main()
