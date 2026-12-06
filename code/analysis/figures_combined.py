"""Figures for the combined two-modality paper.

figc_concept     the monitoring assumption and its four hidden arguments
figc_instrument  the measurement instrument, and what the naive default breaks
figc_harm        distance versus harm, both arms, shared axes
figc_saturate    detection rate versus harm, both arms
figc_metric      the same shift judged by two metrics

Outputs analysis/figures/figc_*.svg and .pdf
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d8d8d8"
RED = "#c44e52"
BLUE = "#4c72b0"
ORANGE = "#dd8452"
GREEN = "#55a868"
PURPLE = "#8172b2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": INK, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "svg.fonttype": "none",
})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight",
                    facecolor="white")
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.path.join(FIG, f"preview_{name}.png"), bbox_inches="tight",
                    facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", name)


def clean(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.5, alpha=0.75)
    ax.set_axisbelow(True)


# --------------------------------------------------------------- 1 concept
def fig_concept():
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, ec, fc="white", lw=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.10",
                                    facecolor=fc, edgecolor=ec, lw=lw))

    box(0.15, 1.50, 2.35, 1.10, BLUE)
    ax.text(1.33, 2.28, "monitor statistic", ha="center", va="center", fontsize=8.8,
            weight="bold")
    ax.text(1.33, 1.82, "$D$", ha="center", va="center", fontsize=11.5)

    box(2.95, 0.30, 4.15, 3.25, RED, fc="#fdf4f4", lw=1.3)
    ax.text(5.02, 4.28, "the mapping a monitoring report assumes", ha="center",
            fontsize=8.4, color=RED, style="italic")
    ax.text(5.02, 3.92, "but it is a function of four more arguments", ha="center",
            fontsize=7.4, color=MUTED)
    args = ["which shift moved", "which sample is inferred",
            "how much was pooled", "which metric defines harm"]
    for i, a in enumerate(args):
        y = 3.28 - i * 0.56
        ax.text(3.24, y, "\u00b7", fontsize=14, color=RED, va="center")
        ax.text(3.56, y, a, fontsize=8.6, color=INK, va="center")
    ax.text(5.02, 0.82, "the monitor observes none of them", ha="center",
            fontsize=7.4, color=RED, style="italic")

    box(7.55, 1.50, 2.30, 1.10, RED)
    ax.text(8.70, 2.28, "model harm", ha="center", va="center", fontsize=8.8,
            weight="bold")
    ax.text(8.70, 1.82, "$H=\\Delta$ metric", ha="center", va="center", fontsize=8.4)

    ax.add_patch(FancyArrowPatch((2.58, 2.05), (2.88, 2.05), arrowstyle="-|>",
                                 mutation_scale=14, color=MUTED, lw=1.5))
    ax.add_patch(FancyArrowPatch((7.15, 2.05), (7.48, 2.05), arrowstyle="-|>",
                                 mutation_scale=14, color=MUTED, lw=1.5))
    save(fig, "figc_concept")


# ------------------------------------------------------------ 2 instrument
def fig_instrument():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(0.15, 5.95, "stage", fontsize=7.4, color=MUTED)
    ax.text(1.85, 5.95, "what we do  (and the default it replaces)", fontsize=7.4,
            color=MUTED)
    ax.text(9.85, 5.95, "what the default breaks", fontsize=7.4, color=RED,
            ha="right")
    ax.plot([0.15, 9.85], [5.84, 5.84], color=GRID, lw=0.9)

    rows = [
        ("sample", "one patient = one sample", "a patient-hour as a sample",
         "100% false alarms on a true null", BLUE),
        ("object", "ragged trajectory on $[0,T^*]$", "pad every stay to the longest",
         "the null is no longer the null", ORANGE),
        ("distance", "kernel statistic, fixed bandwidth",
         "bandwidth re-estimated per test", "the test stops being exact", GREEN),
        ("threshold", "empirical null, disjoint shadow stream",
         "Gaussian limit on the reference split", "10/10 windows alarm", PURPLE),
        ("stream", "per-stream false-alarm rate", "per-batch $\\alpha$",
         "alarms accumulate with length", RED),
    ]
    y = 5.45
    for i, (name, ours, naive, fail, col) in enumerate(rows):
        ax.add_patch(FancyBboxPatch((0.15, y - 0.80), 1.42, 0.74,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=col, edgecolor="none", alpha=0.16))
        ax.text(0.86, y - 0.44, name, ha="center", va="center", fontsize=8.4,
                color=col, weight="bold")
        ax.text(1.85, y - 0.30, ours, va="center", fontsize=7.8, color=INK)
        ax.text(1.85, y - 0.64, naive, va="center", fontsize=7.3, color=MUTED,
                style="italic")
        ax.text(9.85, y - 0.44, fail, ha="right", va="center", fontsize=7.4,
                color=RED)
        if i < len(rows) - 1:
            ax.add_patch(FancyArrowPatch((0.86, y - 0.82), (0.86, y - 0.95),
                                         arrowstyle="-|>", mutation_scale=7,
                                         color=MUTED, lw=0.8))
        y -= 1.06
    save(fig, "figc_instrument")


# ---------------------------------------------------------------- 3 harm
def fig_harm():
    h = pd.read_csv(os.path.join(OUT, "X_harm.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08})

    a = axes[0]
    im = h[h.arm == "imaging"]
    acq = im[im.kind == "acquisition"].sort_values("mmd2")
    a.plot(acq["mmd2"], acq["harm"], "o-", color=BLUE, lw=1.0, ms=3.6,
           markeredgecolor="white", markeredgewidth=0.5,
           label="acquisition ladder (10 levels)")
    dg = im[im.kind == "degradation"]
    a.scatter(dg["mmd2"], dg["harm"], marker="s", s=26, color=ORANGE,
              edgecolor="white", lw=0.5, zorder=4, label="pipeline degradation")
    xs = im[im.kind == "cross_site"]
    a.scatter(xs["mmd2"], xs["harm"], marker="*", s=140, color=RED,
              edgecolor="white", lw=0.6, zorder=5, label="cross-site")
    a.annotate("cross-site\n$-0.128$", (float(xs["mmd2"].iloc[0]), float(xs["harm"].iloc[0])),
               xytext=(0.0052, -0.112), fontsize=6.8, color=RED, ha="left",
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.6))
    a.annotate("noise, 90$\\times$ the distance\nhalf the harm", (0.36967, -0.0671),
               xytext=(0.030, -0.100), fontsize=6.4, color=ORANGE, ha="left",
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5))
    a.annotate("gamma 0.40\n$-0.009$", (0.09708, -0.0086), xytext=(0.030, -0.045),
               fontsize=6.8, color=BLUE,
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    a.set_title("chest radiography", fontsize=8.6, pad=6)
    a.legend(frameon=False, fontsize=7.0, loc="upper left")

    b = axes[1]
    s = h[h.arm == "sepsis"]
    kind_style = {"damaging": (RED, "o", "damaging"),
                  "benign": (MUTED, "o", "benign"),
                  "null": ("#bbbbbb", "x", "null")}
    for k, (col, mk, lab) in kind_style.items():
        d = s[s.kind == k]
        b.scatter(d["mmd2"].clip(lower=1.5e-4), d["harm"], marker=mk, s=24,
                  facecolor=col if k != "benign" else "none", edgecolor=col,
                  lw=0.9, label=lab, zorder=4 if k == "damaging" else 3)
    b.annotate("temperature $\\to$ F\n$-0.0004$", (0.0297, -0.0004),
               xytext=(0.0085, 0.0115), fontsize=6.8, color=INK, ha="left",
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    b.annotate("GCS 100%\n$-0.115$", (0.0333, -0.1151), xytext=(0.060, -0.128),
               fontsize=6.8, color=RED,
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.5))
    b.set_title("sepsis", fontsize=8.6, pad=6)
    b.legend(frameon=False, fontsize=7.0, loc="lower right")

    for ax in axes:
        ax.set_xscale("log")
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xlabel(r"monitor distance  MMD$^2$")
        clean(ax)
        ax.set_xlim(1.2e-4, 0.60)
        ax.set_ylim(-0.185, 0.030)
    axes[0].set_ylabel(r"$\Delta$AUROC")
    save(fig, "figc_harm")


# ------------------------------------------------------------ 4 saturation
def fig_saturate():
    """detection rate within strata of realised harm, both arms pooled"""
    h = pd.read_csv(os.path.join(OUT, "X_harm.csv"))
    s = pd.read_csv(os.path.join(OUT, "X_saturation.csv"))

    harm = dict(zip(h["label"], h["harm"]))
    obs = s.copy()
    obs["harm"] = obs["shift"].map(harm)
    obs = obs.dropna(subset=["harm"])
    obs["abs"] = obs["harm"].abs()

    edges = [0.0, 0.005, 0.03, 0.08, 0.30]
    names = ["$<0.005$\nno harm", "$0.005$-$0.03$", "$0.03$-$0.08$", "$>0.08$"]
    obs["stratum"] = pd.cut(obs["abs"], bins=edges, labels=False,
                            include_lowest=True, right=False)

    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    cols = {"imaging": BLUE, "sepsis": ORANGE}
    rng = np.random.default_rng(0)
    for arm, g in obs.groupby("arm"):
        for k, gg in g.groupby("stratum"):
            jx = k + rng.uniform(-0.16, 0.16, len(gg))
            ax.scatter(jx, gg["detect"], s=22, color=cols[arm], alpha=0.55,
                       edgecolor="white", lw=0.4, zorder=3)
            ax.plot([k - 0.30, k + 0.30], [gg["detect"].mean()] * 2,
                    color=cols[arm], lw=2.2, solid_capstyle="butt", zorder=4)

    ax.axhline(1.0, color=GRID, lw=0.9)
    ax.axhline(0.05, color=MUTED, lw=0.7, ls=(0, (1, 2)))
    ax.text(3.42, 0.09, r"nominal $\alpha$", fontsize=6.4, color=MUTED, ha="right")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7.0)
    ax.set_xlabel("realised harm  $|\\Delta\\mathrm{AUROC}|$")
    ax.set_ylabel("detection rate")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlim(-0.55, 3.55)
    handles = [plt.Line2D([], [], color=c, lw=3, label=a) for a, c in cols.items()]
    ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="lower left")
    clean(ax)
    save(fig, "figc_saturate")


# ---------------------------------------------------------------- 5 metric
def fig_metric():
    m = pd.read_csv(os.path.join(OUT, "X_metric.csv"))
    fig, ax = plt.subplots(figsize=(4.4, 3.4))

    lim = (-0.30, 0.40)
    ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.16, 0.20, "$\\Delta$AUPRC $=$ $\\Delta$AUROC", fontsize=6.8,
            color=MUTED, rotation=38, ha="center")

    im = m[m.arm == "imaging"]
    ax.plot(im["d_auroc"], im["d_auprc"], "o-", color=BLUE, lw=1.1, ms=4.0,
            markeredgecolor="white", markeredgewidth=0.5,
            label="imaging, label prior")
    se = m[m.arm == "sepsis"]
    ax.scatter(se["d_auroc"], se["d_auprc"], s=30, color=RED, marker="s",
               edgecolor="white", lw=0.5, label="sepsis, injected shifts", zorder=4)

    pos = {"chart_delay": (0.010, -0.150, "left"),
           "combo_default": (-0.132, -0.178, "right"),
           "gcs_default_100": (-0.132, -0.246, "right")}
    for _, r in se.iterrows():
        if r["setting"] in pos:
            tx, ty, ha = pos[r["setting"]]
            ax.annotate(r["setting"].replace("_", " "),
                        (r["d_auroc"], r["d_auprc"]), xytext=(tx, ty), ha=ha,
                        fontsize=6.4, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5,
                                        shrinkA=1, shrinkB=3))

    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel(r"$\Delta$AUROC")
    ax.set_ylabel(r"$\Delta$AUPRC")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.legend(frameon=False, fontsize=6.9, loc="upper left")
    clean(ax)
    save(fig, "figc_metric")


def main():
    fig_concept()
    fig_instrument()
    fig_harm()
    fig_saturate()
    fig_metric()


if __name__ == "__main__":
    main()
