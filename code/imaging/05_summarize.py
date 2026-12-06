"""Step 5 — combine the three detectors into one figure + table.

    python 05_summarize.py [prefix]

``prefix`` selects a vector set: "" for the from-scratch CNN run,
"xrv_" for the CXR-pretrained backbone run.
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
METHODS = [("TAE", "TAE (image)"), ("BBSD", "BBSD (output)"), ("JOINT_joint", "TAE+BBSD")]
LEVELS = [("gamma070", "gamma 0.70 (strong)"), ("gamma090", "gamma 0.90 (mild)")]
COLORS = {"TAE": "#4C72B0", "BBSD": "#C44E52", "JOINT_joint": "#8172B2"}
ONSET = 5

PREFIX = sys.argv[1] if len(sys.argv) > 1 else ""
TAG = f"_{PREFIX.rstrip('_')}" if PREFIX else ""


def load(method: str, level: str) -> dict:
    with open(os.path.join(OUT, f"{PREFIX}{method}_{level}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    os.makedirs(FIGS, exist_ok=True)
    data = {(m, l): load(m, l) for m, _ in METHODS for l, _ in LEVELS}

    fig = plt.figure(figsize=(13.5, 9), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.45, wspace=0.3)

    # ---- (a) discrete test
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(METHODS))
    w = 0.36
    for j, (lv, _) in enumerate(LEVELS):
        vals = [data[(m, lv)]["discrete"]["mmd2"] for m, _ in METHODS]
        ps = [data[(m, lv)]["discrete"]["p_value"] for m, _ in METHODS]
        bars = ax.bar(x + (j - 0.5) * w, vals, w,
                      color=["#9ecae1", "#4C72B0"] if j == 0 else ["#f4a582", "#C44E52"],
                      edgecolor="k", linewidth=0.4, alpha=0.9)
        for b, p in zip(bars, ps):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.35,
                    f"p={p:.3f}", ha="center", fontsize=6, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in METHODS], fontsize=8)
    ax.set_ylabel("MMD$^2$ (discrete test)")
    ax.set_title("(a) one-shot test: control vs monitored stream", fontsize=9, pad=14)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 5e-2)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(["strong", "mild"], fontsize=7, loc="lower right")

    # ---- (b) MMD^2 series per level
    for k, (lv, lv_name) in enumerate(LEVELS):
        ax = fig.add_subplot(gs[0, k + 1])
        for m, name in METHODS:
            s = np.array(data[(m, lv)]["stream_stats"], dtype=float)
            ax.plot(np.arange(1, len(s) + 1), s, "-o", ms=3, lw=1.3, color=COLORS[m], label=name)
        ax.axvline(ONSET + 0.5, ls="--", c="k", lw=0.9)
        top = ax.get_ylim()[1]
        ax.text(ONSET + 0.55, top * 0.97, "drift starts", fontsize=6.5, va="top")
        ax.set_title(f"(b{k+1}) windowed MMD$^2$ — {lv_name}", fontsize=9)
        ax.set_xlabel("monitoring window")
        ax.set_ylabel("MMD$^2$" if k == 0 else "")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7)

    # ---- (c) CUSUM for the strong level
    ax = fig.add_subplot(gs[1, :2])
    for m, name in METHODS:
        spc = data[(m, "gamma070")]["spc_drift"]
        up = np.array(spc["cusum_up"])
        dn = -np.array(spc["cusum_dn"])
        stat = np.maximum(up, dn)
        ax.plot(np.arange(1, len(stat) + 1), np.log10(1.0 + stat), "-o", ms=3.5, lw=1.4,
                color=COLORS[m], label=f"{name}  (h={spc['h']:.1f})")
    h_ref = float(np.mean([data[(m, "gamma070")]["spc_drift"]["h"] for m, _ in METHODS]))
    ax.axhline(np.log10(1.0 + h_ref), ls=":", c="gray", lw=1, label=f"threshold ≈ {h_ref:.1f}")
    ax.axvline(ONSET + 0.5, ls="--", c="k", lw=0.9)
    ax.set_title("(c) sequential CUSUM-SPC on the strong drift", fontsize=9)
    ax.set_xlabel("monitoring window")
    ax.set_ylabel("log$_{10}$(1 + CUSUM)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # ---- (d) summary table
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [["method", "level", "MMD²", "p", "alarm", "delay"]]
    for m, name in METHODS:
        for lv, _ in LEVELS:
            d = data[(m, lv)]
            spc = d["spc_drift"]
            rows.append([name.replace(" (image)", "").replace(" (output)", ""),
                         "strong" if lv == "gamma070" else "mild",
                         f"{d['discrete']['mmd2']:.3f}",
                         f"{d['discrete']['p_value']:.3f}",
                         "—" if spc["alarm_window"] is None else str(spc["alarm_window"]),
                         "—" if spc["delay"] is None else str(spc["delay"])])
    table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1, 1.5)
    ax.set_title("(d) summary", fontsize=9)

    fig.suptitle("TAE vs BBSD vs TAE+BBSD — NIH ChestX-ray14, 10 windows x 300 images, "
                 "drift injected from window 6", fontsize=10, y=0.98)
    png = os.path.join(FIGS, f"detector_comparison{TAG}.png")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)

    lines = ["# Detector comparison — TAE vs BBSD vs TAE+BBSD" + (f" ({PREFIX.rstrip('_')})" if PREFIX else ""),
             "",
             "10 windows x 300 images, drift injected from window 6. "
             "Reference = 1,500 control samples. alpha = 0.05.", "",
             "| method | level | features | discrete MMD² | p | SPC alarm | delay | false alarm before onset |",
             "|---|---|---|---|---|---|---|---|"]
    for m, name in METHODS:
        for lv, _ in LEVELS:
            d = data[(m, lv)]
            spc = d["spc_drift"]
            lines.append("| %s | %s | %d | %.4f | %.3f | %s | %s | %s |" % (
                name, "strong" if lv == "gamma070" else "mild", d["n_features"],
                d["discrete"]["mmd2"], d["discrete"]["p_value"],
                "—" if spc["alarm_window"] is None else spc["alarm_window"],
                "—" if spc["delay"] is None else spc["delay"],
                "yes" if spc["false_alarm_before_onset"] else "no"))
    lines += ["", "Null stream (no drift) SPC alarms: " + ", ".join(
        f"{name}={data[(m, 'gamma070')]['spc_null']['alarm_window']}" for m, name in METHODS)]
    bal = os.path.join(OUT, f"{PREFIX}JOINT_joint_balanced_gamma070.json")
    if os.path.exists(bal):
        b = json.load(open(bal, encoding="utf-8"))
        lines += ["", "Balanced concatenation (each block / sqrt(dim)) on the strong drift: "
                      f"MMD²={b['discrete']['mmd2']:.4f}, p={b['discrete']['p_value']:.3f}, "
                      f"alarm={b['spc_drift']['alarm_window']}."]
    with open(os.path.join(HERE, f"RESULTS_DETECTORS{TAG}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", png)


if __name__ == "__main__":
    main()
