"""Regenerate every figure in one unified style, for the final manuscript.

Differences from the working figures:
  * no embedded suptitle (the caption lives in the paper)
  * one palette throughout: input channel blue, output channel red
  * Wilson intervals drawn on every rate
  * bootstrap intervals drawn on every AUROC change
  * 220 dpi, sized to a full-width journal figure

Output: figures/final/fig1..fig7.png

Run:  python 50_make_figures.py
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
DEST = os.path.join(HERE, "figures", "final")

IN_C = "#2F5D8A"      # input channel
OUT_C = "#A63A32"     # output channel
GREY = "#4D4D4D"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
}
plt.rcParams.update(STYLE)


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, (c - h)), min(1.0, (c + h))


def bars(ax, values, errs, colors, labels, title=None):
    x = np.arange(len(values))
    ax.bar(x, values, yerr=errs, color=colors, width=0.62, capsize=2.5,
           error_kw={"lw": 0.8, "ecolor": "#333333"})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if title:
        ax.set_title(title, loc="left")
    ax.set_ylim(0, 1.06)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- fig 1

def fig1():
    rep = json.load(open(os.path.join(OUT, "repeats_shadow_raw.json"), encoding="utf-8"))
    regimes = [("strong", "Strong\nacquisition"), ("mild", "Mild\nacquisition"),
               ("label", "Label prior\n4.4% to 25%"), ("null", "Null stream\n(false alarm)")]
    methods = [("TAE", "Input", IN_C), ("BBSD", "Output", OUT_C), ("JOINT", "Fused", "#7A7A7A")]

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    width = 0.26
    for i, (m, lab, col) in enumerate(methods):
        vals, errs = [], []
        for key, _ in regimes:
            sel = [x for x in rep if x["method"] == m and x["regime"] == key]
            if key == "null":
                k = sum(1 for x in sel if x["alarm"] is not None)
            else:
                k = sum(1 for x in sel if x["alarm"] is not None)
            n = len(sel)
            lo, hi = wilson(k, n)
            vals.append(k / n)
            errs.append([max(0.0, k / n - lo), max(0.0, hi - k / n)])
        x = np.arange(len(regimes)) + (i - 1) * width
        ax.bar(x, vals, width=width, color=col, label=lab, yerr=np.array(errs).T,
               capsize=2, error_kw={"lw": 0.7, "ecolor": "#333333"})
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels([lab for _, lab in regimes])
    ax.set_ylabel("alarm rate")
    ax.set_ylim(0, 1.08)
    ax.axhline(0.05, ls=":", lw=0.8, color="#666666")
    ax.text(-0.45, 0.062, "nominal 5%", fontsize=6.5, color="#666666", ha="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02))
    fig.savefig(os.path.join(DEST, "fig1_detection_rates.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 2

def dose_curve(records, method, metric):
    gammas = sorted({r["gamma"] for r in records}, reverse=True)
    g, rate, lo, hi = [], [], [], []
    for x in gammas:
        rows = [r for r in records if r["method"] == method and abs(r["gamma"] - x) < 1e-9]
        k = sum(1 for r in rows if (r["p"] < 0.05 if metric == "p" else r["alarm"] is not None))
        n = len(rows)
        a, b = wilson(k, n)
        g.append(x)
        rate.append(k / n)
        lo.append(max(0.0, k / n - a))
        hi.append(max(0.0, b - k / n))
    return np.array(g), np.array(rate), np.array(lo), np.array(hi)


def half_point(g, rate):
    for i in range(len(g) - 1):
        if rate[i] < 0.5 <= rate[i + 1]:
            return g[i] + (0.5 - rate[i]) / (rate[i + 1] - rate[i]) * (g[i + 1] - g[i])
    return None


def fig2():
    dose = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (metric, title) in zip(axes, (("p", "(a) one-shot test"), ("alarm", "(b) sequential monitor"))):
        for m, lab, col, mk in (("TAE", "Input channel", IN_C, "o"), ("BBSD", "Output channel", OUT_C, "s")):
            g, r, lo, hi = dose_curve(dose, m, metric)
            ax.errorbar(g, r, yerr=[lo, hi], marker=mk, ms=4, lw=1.4, capsize=2.5,
                        color=col, label=lab)
            hp = half_point(g, r)
            if hp:
                ax.axvline(hp, ls=":", lw=0.8, color=col, alpha=0.7)
        ax.set_xlim(1.02, 0.68)
        ax.set_xticks([1.00, 0.95, 0.92, 0.90, 0.85, 0.80, 0.70])
        ax.set_xlabel(r"$\gamma$  (1.00 = no drift)")
        ax.set_title(title, loc="left")
        ax.grid()
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("detection rate")
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(os.path.join(DEST, "fig2_dose_response.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 3

def fig3():
    d = json.load(open(os.path.join(OUT, "temporal_drift.json"), encoding="utf-8"))
    meta = d["meta"]
    w = np.array([m["mean_width"] for m in meta])
    widx = np.arange(1, len(w) + 1)
    tae = np.array(d["results"]["TAE"]["stream_stats"])
    bbsd = np.array(d["results"]["BBSD"]["stream_stats"])

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.plot(widx, tae, marker="o", ms=3.6, lw=1.3, color=IN_C, label="Input channel (statistic)")
    ax.plot(widx, bbsd, marker="s", ms=3.6, lw=1.3, color=OUT_C, label="Output channel (statistic)")
    ax.set_xlabel("monitoring window (patients in archive order)")
    ax.set_ylabel(r"MMD$^2$ vs reference")
    ax.grid()
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    ax2.plot(widx, w, ls="--", lw=1.1, color="#5B8C5A", marker="^", ms=3.2,
             label="Mean original width (external signal)")
    ax2.set_ylabel("mean original image width (px)", color="#3F6B3E")
    ax2.tick_params(axis="y", colors="#3F6B3E")
    for s in ("top",):
        ax2.spines[s].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.set_ylim(-0.006, 0.148)
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=6.5)
    ax.text(0.0, 1.0, "", transform=ax.transAxes)
    fig.savefig(os.path.join(DEST, "fig3_temporal.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 4 / 5

def fig4():
    raw = json.load(open(os.path.join(OUT, "label_dose_raw.json"), encoding="utf-8"))
    preps = sorted({x["prevalence"] for x in raw})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (metric, title) in zip(axes, (("p", "(a) one-shot test"), ("alarm", "(b) sequential monitor"))):
        for m, lab, col, mk in (("TAE", "Input channel", IN_C, "o"), ("BBSD", "Output channel", OUT_C, "s")):
            rate, lo, hi = [], [], []
            for pv in preps:
                rows = [x for x in raw if x["method"] == m and x["prevalence"] == pv]
                k = sum(1 for x in rows if (x["p"] < 0.05 if metric == "p" else x["alarm"] is not None))
                n = len(rows)
                a, b = wilson(k, n)
                rate.append(k / n)
                lo.append(max(0.0, k / n - a))
                hi.append(max(0.0, b - k / n))
            ax.errorbar(preps, rate, yerr=[lo, hi], marker=mk, ms=4, lw=1.4, capsize=2.5,
                        color=col, label=lab)
        ax.set_xlabel("Effusion prevalence in windows 6-10")
        ax.set_title(title, loc="left")
        ax.grid()
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("detection rate")
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(frameon=False, loc="center right")
    fig.savefig(os.path.join(DEST, "fig4_label_dose.png"))
    plt.close(fig)


def fig5():
    raw = json.load(open(os.path.join(OUT, "sample_size_raw.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    totals = [450, 750, 1500]
    ax = axes[0]
    for m, lab, col, mk in (("TAE", "Input", IN_C, "o"), ("BBSD", "Output", OUT_C, "s")):
        for regime, ls in (("acq", "-"), ("label", "--")):
            rate, lo, hi = [], [], []
            for total in totals:
                rows = [x for x in raw if x["method"] == m and x["total"] == total and x["win"] == 150]
                k = sum(1 for x in rows if x[regime])
                n = len(rows)
                a, b = wilson(k, n)
                rate.append(k / n)
                lo.append(max(0.0, k / n - a))
                hi.append(max(0.0, b - k / n))
            ax.errorbar(range(len(totals)), rate, yerr=[lo, hi], marker=mk, ms=4, ls=ls,
                        lw=1.3, capsize=2.5, color=col,
                        label=f"{lab} — {'acquisition' if regime == 'acq' else 'label prior'}")
    ax.set_xticks(range(len(totals)))
    ax.set_xticklabels([str(t) for t in totals])
    ax.set_xlabel("monitored images (window = 150)")
    ax.set_title("(a) more images, more power", loc="left")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=6, loc="lower right")

    ax = axes[1]
    configs = [(300, 5), (150, 10), (100, 15), (75, 20)]
    x = np.arange(len(configs))
    for i, (m, lab, col, mk) in enumerate((("TAE", "Input", IN_C, "o"), ("BBSD", "Output", OUT_C, "s"))):
        vals = []
        for w, n in configs:
            rows = [y for y in raw if y["method"] == m and y["win"] == w and y["n_win"] == n]
            vals.append(np.mean([y["acq"] for y in rows]) if rows else np.nan)
        ax.plot(x + (i - 0.5) * 0.1, vals, marker=mk, ms=5, lw=1.4, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}×{n}" for w, n in configs])
    ax.set_xlabel("window size × number of windows (total 1,500)")
    ax.set_title("(b) at a fixed budget", loc="left")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")

    for ax in axes:
        ax.grid()
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("alarm rate")
    fig.savefig(os.path.join(DEST, "fig5_sample_size.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 6

def fig6():
    nih = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    chx = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["records"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (m, title) in zip(axes, (("TAE", "Input channel"), ("BBSD", "Output channel"))):
        col = IN_C if m == "TAE" else OUT_C
        for label, recs, ls, alpha in (("NIH", nih, "-", 1.0), ("CheXpert", chx, "--", 0.8)):
            g, r, lo, hi = dose_curve(recs, m, "alarm")
            ax.errorbar(g, r, yerr=[lo, hi], marker="o" if label == "NIH" else "s", ms=4,
                        ls=ls, lw=1.4, capsize=2.5, color=col, alpha=alpha, label=label)
            hp = half_point(g, r)
            if hp:
                ax.axvline(hp, ls=":", lw=0.8, color=col, alpha=0.5)
        ax.set_xlim(1.02, 0.68)
        ax.set_xticks([1.00, 0.95, 0.92, 0.90, 0.85, 0.80, 0.70])
        ax.set_xlabel(r"$\gamma$")
        ax.set_title(title, loc="left")
        ax.grid()
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("alarm rate")
    axes[0].set_ylim(-0.03, 1.05)
    fig.savefig(os.path.join(DEST, "fig6_chexpert.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 7

def fig7():
    ext = json.load(open(os.path.join(OUT, "gamma_extended.json"), encoding="utf-8"))["rows"]
    ops = json.load(open(os.path.join(OUT, "operator_harm.json"), encoding="utf-8"))["records"]
    boot = json.load(open(os.path.join(OUT, "auroc_bootstrap.json"), encoding="utf-8"))["results"]
    bmap = {r["shift"]: r for r in boot}
    chx = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["cross_site"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (m, title, dkey) in zip(axes, (("TAE", "Input channel", "mmd2"),
                                           ("BBSD", "Output channel", "mmd2_out"))):
        col = IN_C if m == "TAE" else OUT_C
        pts = sorted(ext, key=lambda r: r[dkey])
        gx = [p[dkey] for p in pts]
        gy = [p["delta"] for p in pts]
        glo = [p["delta"] - p["lo"] for p in pts]
        ghi = [p["hi"] - p["delta"] for p in pts]
        ax.errorbar(gx, gy, yerr=[glo, ghi], marker="o", ms=3.6, lw=1.2, capsize=1.6,
                    color=col, elinewidth=0.7, label="gamma ladder")

        offs = {"jpeg": (7, -14), "down": (-34, 9), "blur": (7, 8), "noise": (7, 3)}
        for op in ("jpeg", "down", "blur", "noise"):
            row = next((r for r in ops if r["operator"] == op and r["method"] == m), None)
            b = bmap.get("op " + op)
            if not row or not b:
                continue
            ax.errorbar(row["mmd2"], b["delta"],
                        yerr=[[b["delta"] - b["lo"]], [b["hi"] - b["delta"]]],
                        fmt="D", ms=4.2, color=GREY, capsize=2, lw=0.8)
            ax.annotate(op, (row["mmd2"], b["delta"]), textcoords="offset points",
                        xytext=offs[op], fontsize=6.5, color=GREY)

        b = bmap["CheXpert (cross-site)"]
        ax.errorbar(chx[m]["mmd2"], b["delta"],
                    yerr=[[b["delta"] - b["lo"]], [b["hi"] - b["delta"]]],
                    fmt="*", ms=13, color="black", capsize=2.5, lw=0.9, zorder=5)
        ax.annotate("CheXpert", (chx[m]["mmd2"], b["delta"]), textcoords="offset points",
                    xytext=(8, -2), fontsize=7)
        ax.axhline(0, ls="--", lw=0.7, color="#666666")
        ax.set_xscale("log")
        ax.set_xlabel("shift size (MMD$^2$, log scale)")
        ax.set_title(title, loc="left")
        ax.grid(which="both")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(r"$\Delta$ macro AUROC  (95% bootstrap CI)")
    axes[0].set_ylim(-0.22, 0.04)
    fig.savefig(os.path.join(DEST, "fig7_harm.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs(DEST, exist_ok=True)
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        fn()
        print("  ", fn.__name__, flush=True)
    print("wrote 7 figures to", DEST)


if __name__ == "__main__":
    main()
