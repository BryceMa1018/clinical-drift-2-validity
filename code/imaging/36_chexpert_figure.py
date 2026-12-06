"""CheXpert vs NIH — does the dose-response replicate at a second institution?

Run:  python 36_chexpert_figure.py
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
ALPHA = 0.05


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def curve(records, method):
    gammas = sorted({r["gamma"] for r in records}, reverse=True)
    g, rate, lo, hi = [], [], [], []
    for x in gammas:
        rows = [r for r in records if r["method"] == method and abs(r["gamma"] - x) < 1e-9]
        k = sum(1 for r in rows if r["alarm"] is not None)
        n = len(rows)
        a, b = wilson(k, n)
        g.append(x)
        rate.append(k / n)
        lo.append(max(0.0, k / n - a))
        hi.append(max(0.0, b - k / n))
    return np.array(g), np.array(rate), np.array(lo), np.array(hi)


def half_point(g, rate):
    """g descending (gamma falling), rate rising — find the 0.5 crossing."""
    for i in range(len(g) - 1):
        if rate[i] < 0.5 <= rate[i + 1]:
            return g[i] + (0.5 - rate[i]) / (rate[i + 1] - rate[i]) * (g[i + 1] - g[i])
    return None


def main() -> None:
    nih = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    chx_raw = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))
    chx = chx_raw["records"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=150, sharey=True)
    summary = []
    for ax, (method, color, marker) in zip(axes, METHODS):
        lines = []
        for label, recs, ls, alpha in (("NIH", nih, "-", 1.0), ("CheXpert", chx, "--", 0.85)):
            g, r, lo, hi = curve(recs, method)
            ax.errorbar(g, r, yerr=[lo, hi], marker=marker, ls=ls, ms=5, lw=1.6, capsize=3,
                        color=color, alpha=alpha, label=label)
            hp = half_point(g, r)
            if hp:
                ax.axvline(hp, ls=":", lw=1, color=color, alpha=0.45)
                lines.append(f"{label}: 50% at γ={hp:.3f}")
            summary.append((method, label, hp))
        ax.set_xlim(1.02, 0.68)
        ax.set_xticks([1.00, 0.95, 0.92, 0.90, 0.85, 0.80, 0.70])
        ax.set_xticklabels(["1.00", "0.95", "0.92", "0.90", "0.85", "0.80", "0.70"], fontsize=7.5)
        ax.set_xlabel("gamma  (1.00 = no drift)")
        ax.set_title(method, fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.03, 1.05)
        ax.legend(fontsize=8, loc="upper left")
        ax.text(0.03, 0.62, "\n".join(lines), fontsize=7, color=color,
                transform=ax.transAxes, va="top")
    axes[0].set_ylabel("alarm rate")

    fig.suptitle("Dose-response replicates across institutions — same protocol, same operators, "
                 "different hospital", fontsize=9.5)
    fig.tight_layout()
    png = os.path.join(FIGS, "fig6_chexpert.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)

    print("\n%-5s %-9s %10s" % ("method", "site", "50% gamma"))
    for m, lab, hp in summary:
        print("%-5s %-9s %10s" % (m, lab, "-" if hp is None else f"{hp:.3f}"))
    print("\ncross-site MMD:", {k: round(v["mmd2"], 4) for k, v in chx_raw["cross_site"].items()})


if __name__ == "__main__":
    main()
