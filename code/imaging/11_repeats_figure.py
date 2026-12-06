"""Phase 1 summary figure — detection rates and false-alarm rates over 30 repeats.

Run:  python 11_repeats_figure.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FIGS = os.path.join(HERE, "figures")

REGIMES = [("strong", "strong\nacquisition"), ("mild", "mild\nacquisition"),
           ("label", "label prior\n4%→25%"), ("null", "null stream\n(false alarm)")]
METHODS = [("TAE", "TAE (image)", "#4C72B0"), ("BBSD", "BBSD (output)", "#C44E52"),
           ("JOINT", "TAE+BBSD", "#8172B2")]
ALPHA = 0.05


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - half) / d, (c + half) / d


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "repeats_raw.json")
    raw = json.load(open(src, encoding="utf-8"))
    n_per = len({x["repeat"] for x in raw})

    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=150)
    width = 0.26
    xs = np.arange(len(REGIMES))
    for j, (m, label, color) in enumerate(METHODS):
        rates, err_lo, err_hi = [], [], []
        for regime, _ in REGIMES:
            rows = [x for x in raw if x["method"] == m and x["regime"] == regime]
            key = "p" if regime != "null" else "alarm"
            if regime == "null":
                k = sum(1 for x in rows if x["alarm"] is not None)
            else:
                k = sum(1 for x in rows if x["p"] is not None and x["p"] < ALPHA)
            n = len(rows)
            lo, hi = wilson(k, n)
            rates.append(k / n)
            err_lo.append(max(0.0, k / n - lo))
            err_hi.append(max(0.0, hi - k / n))
        pos = xs + (j - 1) * width
        ax.bar(pos, rates, width, color=color, edgecolor="k", linewidth=0.4,
               label=label, alpha=0.9)
        ax.errorbar(pos, rates, yerr=[err_lo, err_hi], fmt="none", ecolor="k",
                    elinewidth=0.8, capsize=2.5)
        for x, r in zip(pos, rates):
            ax.text(x, r + 0.03, f"{r*100:.0f}%", ha="center", fontsize=6.5)

    ax.axhline(ALPHA, ls=":", c="gray", lw=1)
    ax.text(len(REGIMES) - 0.45, ALPHA + 0.02, "nominal 5%", fontsize=6.5, color="gray")
    ax.set_xticks(xs)
    ax.set_xticklabels([n for _, n in REGIMES], fontsize=8)
    ax.set_ylabel("detection rate (discrete test, p<0.05)")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"Detection rate over {n_per} repeats (95% Wilson CI). "
                 "Last group = false-alarm rate on a drift-free stream.", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    png = os.path.join(FIGS, os.path.splitext(os.path.basename(src))[0] + "_rates.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)


if __name__ == "__main__":
    main()
