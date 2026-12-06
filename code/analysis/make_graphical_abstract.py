"""Graphical abstract for paper 2 (JBI).

Elsevier wants a single self-explanatory image, at least 531 x 1328 pixels (h x w), legible at
5 x 13 cm. This one is three zones: what was done, then the two headline results as real scatter
plots, each annotated with the comparison that carries the paper.

Left  : the two cohorts, twenty controlled perturbations, two measurements on the same admissions.
Middle: chest radiography — distance against loss of AUROC.
Right : sepsis — the same, with two shifts of almost equal distance and 288-fold different cost.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

TAB = r"D:\drift_monitoring\paper2_drift_not_harm\results\tables\X_harm.csv"
OUT = r"D:\drift_monitoring\paper2_drift_not_harm\results\figures"
SUB = r"D:\drift_monitoring\paper2_drift_not_harm\submission"

INK = "#23272e"
SOFT = "#6b7480"
PAPER = "#ffffff"
BLUE = "#2b6cb0"
AMBER = "#b7791f"
RED = "#c53030"
GRID = "#e6e9ed"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 8, "axes.linewidth": 0.9,
                     "axes.spines.top": False, "axes.spines.right": False})


def chip(ax, x, y, w, h, text, color, fs=7.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.35",
                                fc="#f6f7f9", ec=color, lw=1.1, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4,
            linespacing=1.35)


def down(ax, x, y0, y1, color=SOFT):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=9))


def method_zone(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis("off")

    chip(ax, 5, 18.6, 8.8, 1.7, "chest radiography  ·  14,000 images", BLUE)
    chip(ax, 5, 16.6, 8.8, 1.7, "sepsis  ·  9,976 admissions", AMBER)
    down(ax, 5, 15.7, 14.9)
    chip(ax, 5, 13.8, 8.8, 1.9, "20 controlled perturbations", SOFT)

    ax.annotate("", xy=(2.7, 12.4), xytext=(4.3, 12.9),
                arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.1, mutation_scale=9))
    ax.annotate("", xy=(7.3, 12.4), xytext=(5.7, 12.9),
                arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.1, mutation_scale=9))
    chip(ax, 2.7, 11.2, 4.4, 2.0, "drift\ndistance", BLUE)
    chip(ax, 7.3, 11.2, 4.4, 2.0, "$\\Delta$AUROC on the\nsame admissions", AMBER, fs=6.5)

    ax.text(5, 8.6, "both measured on\nthe same admissions", ha="center", va="center",
            fontsize=6.9, color=SOFT, style="italic", linespacing=1.4)
    ax.text(5, 5.9, "does the first\nforecast the second?", ha="center", va="center",
            fontsize=7.8, color=INK, linespacing=1.45)
    ax.annotate("", xy=(9.7, 3.4), xytext=(1.0, 3.4),
                arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.2, mutation_scale=11))


def scatter(ax, d, title, color, xlim, ylim, xticks):
    ax.scatter(d.mmd2, d.harm, s=52, facecolor=color, edgecolor="white", linewidth=0.9,
               alpha=0.92, zorder=4)
    ax.axhline(0, color=SOFT, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_title(title, fontsize=9.4, color=INK, pad=7, loc="left")
    ax.set_xlabel("drift distance", fontsize=7.6, color=SOFT)
    ax.set_ylabel("$\\Delta$ AUROC", fontsize=7.6, color=SOFT)
    ax.tick_params(labelsize=7.2, colors=INK, length=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9ced4")


def main():
    d = pd.read_csv(TAB)
    img = d[d.arm == "imaging"]
    sep = d[d.arm == "sepsis"]

    fig = plt.figure(figsize=(13.28, 5.31))
    ax0 = fig.add_axes([0.005, 0.02, 0.215, 0.90])
    ax1 = fig.add_axes([0.290, 0.16, 0.270, 0.64])
    ax2 = fig.add_axes([0.648, 0.16, 0.270, 0.64])

    method_zone(ax0)
    scatter(ax1, img, "chest radiography", BLUE, (-0.02, 0.41), (-0.20, 0.05),
            [0.0, 0.1, 0.2, 0.3, 0.4])
    scatter(ax2, sep, "sepsis", AMBER, (-0.004, 0.050), (-0.20, 0.05),
            [0.0, 0.01, 0.02, 0.03, 0.04])

    # ---- imaging: 24x the distance, a sixth the cost
    a = img[img.label == "cross-site (CheXpert)"].iloc[0]
    b = img[img.label == "gamma 0.40"].iloc[0]
    for p in (a, b):
        ax1.scatter([p.mmd2], [p.harm], s=120, facecolor="none", edgecolor=BLUE, lw=1.6, zorder=6)
    ax1.plot([a.mmd2, b.mmd2], [a.harm, b.harm], color=BLUE, lw=1.0, ls=(0, (2, 1.6)), zorder=3)
    ax1.annotate("24$\\times$ the distance,\na sixth the cost",
                 xy=(0.052, -0.070), xytext=(0.150, -0.062), fontsize=7.4, color=BLUE,
                 ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.28", fc=PAPER, ec=BLUE, lw=0.9),
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9, mutation_scale=8,
                                 shrinkA=3, shrinkB=2), zorder=7)

    # ---- sepsis: equal distance, 288-fold difference in cost
    c = sep[sep.label == "gcs_default_100"].iloc[0]
    e = sep[sep.label == "temp_fahrenheit"].iloc[0]
    xm = (c.mmd2 + e.mmd2) / 2
    ax2.plot([xm, xm], [e.harm, c.harm], color=RED, lw=1.4, zorder=5)
    for p in (c, e):
        ax2.scatter([p.mmd2], [p.harm], s=120, facecolor="none", edgecolor=RED, lw=1.6, zorder=6)
        ax2.plot([p.mmd2, xm], [p.harm, p.harm], color=RED, lw=1.0, ls=(0, (2, 1.6)), zorder=5)
    ax2.annotate("the same distance,\n288$\\times$ the cost",
                 xy=(0.0348, -0.040), fontsize=7.4, color=RED, ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.30", fc=PAPER, ec=RED, lw=0.9), zorder=7)

    fig.text(0.005, 0.955, "Detecting drift is not detecting harm",
             fontsize=10.4, color=INK, fontweight="bold")
    fig.text(0.290, 0.925, "a drift statistic measures the first and not the second",
             fontsize=8.4, color=SOFT, style="italic")

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SUB, exist_ok=True)
    for path in (OUT, SUB):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(path, f"graphical_abstract.{ext}"), dpi=300,
                        facecolor=PAPER, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote graphical_abstract")


if __name__ == "__main__":
    main()
