"""Sample-size figure — how many monitored images are enough?

Run:  python 31_sample_size_figure.py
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
METHODS = [("TAE", "#4C72B0", "o"), ("BBSD", "#C44E52", "s")]


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main() -> None:
    raw = json.load(open(os.path.join(OUT, "sample_size_raw.json"), encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=150)

    # ---- (a) fixed window 150, vary number of windows -> vary total images
    totals = [450, 750, 1500]
    for method, color, marker in METHODS:
        for regime, ls in (("acq", "-"), ("label", "--")):
            rates, lo, hi = [], [], []
            for total in totals:
                rows = [x for x in raw if x["method"] == method and x["total"] == total
                        and x["win"] == 150]
                k, n = sum(1 for x in rows if x[regime]), len(rows)
                a, b = wilson(k, n)
                rates.append(k / n)
                lo.append(max(0.0, k / n - a))
                hi.append(max(0.0, b - k / n))
            ax1.errorbar(range(len(totals)), rates, yerr=[lo, hi], marker=marker, ls=ls, ms=5,
                         capsize=3, color=color,
                         label=f"{method} — {'acquisition' if regime == 'acq' else 'label prior'}")
    ax1.set_xlabel("monitored images (window = 150)")
    ax1.set_ylabel("alarm rate")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xticks(range(len(totals)))
    ax1.set_xticklabels([str(t) for t in totals])
    ax1.grid(alpha=0.3)
    ax1.set_title("(a) more images → more power", fontsize=9)
    ax1.legend(fontsize=6.5, loc="upper left")

    # ---- (b) fixed budget 1500, vary window size
    configs = [(300, 5), (150, 10), (100, 15), (75, 20)]
    labels = [f"{w}x{n}" for w, n in configs]
    xs = np.arange(len(configs))
    for i, (method, color, marker) in enumerate(METHODS):
        vals = []
        for w, n in configs:
            rows = [x for x in raw if x["method"] == method and x["win"] == w and x["n_win"] == n]
            vals.append(np.mean([x["acq"] for x in rows]) if rows else np.nan)
        ax2.plot(xs + (i - 0.5) * 0.08, vals, marker=marker, ms=6, lw=1.6, color=color,
                 label=f"{method} (acquisition)")
        vals = []
        for w, n in configs:
            rows = [x for x in raw if x["method"] == method and x["win"] == w and x["n_win"] == n]
            vals.append(np.mean([x["label"] for x in rows]) if rows else np.nan)
        ax2.plot(xs + (i - 0.5) * 0.08, vals, marker=marker, ms=5, lw=1.2, ls="--",
                 color=color, alpha=0.7, label=f"{method} (label prior)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("window size x number of windows (all = 1,500 images)")
    ax2.set_ylabel("alarm rate")
    ax2.set_ylim(-0.03, 1.05)
    ax2.grid(alpha=0.3)
    ax2.set_title("(b) at fixed budget, fewer + larger windows win", fontsize=9)
    ax2.legend(fontsize=6.5, loc="lower left")

    fig.suptitle("NIH ChestX-ray14 - sample-size sensitivity, leakage-free arm, "
                 "shadow-calibrated (30 repeats)", fontsize=9)
    fig.tight_layout()
    png = os.path.join(FIGS, "fig5_sample_size.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)


if __name__ == "__main__":
    main()
