"""Temporal-drift figure — does the detector statistic track the acquisition hardware?

The y-axis on the right is the mean original image width of each window: a direct,
label-free measurement of which scanner produced those images. Nothing in the
detector sees it.

Run:  python 20_temporal_figure.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FIGS = os.path.join(HERE, "figures")

COLORS = {"TAE": "#4C72B0", "BBSD": "#C44E52"}


def main() -> None:
    d = json.load(open(os.path.join(OUT, "temporal_drift.json"), encoding="utf-8"))
    meta = pd.DataFrame(d["meta"])
    res = d["results"]
    n = len(meta)
    x = np.arange(1, n + 1)

    width = meta["mean_width"].to_numpy()
    ref_width = float(width[:3].mean())          # the era the model was deployed in
    dev = np.abs(width - ref_width) / ref_width  # relative geometry change

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    for method in ["TAE", "BBSD"]:
        s = np.array(res[method]["stream_stats"])
        rho, p = spearmanr(s, dev)
        ax.plot(x, s, "-o", ms=4, lw=1.5, color=COLORS[method],
                label=f"{method}  (Spearman vs geometry: ρ={rho:+.2f}, p={p:.3f})")
    ax.set_xlabel("monitoring window  (patients in acquisition order)")
    ax.set_ylabel("MMD$^2$ versus the deployment-era reference")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x, width, "--s", ms=4, lw=1.2, color="#55A868",
             label="mean original width (px) — external ground truth")
    ax2.set_ylabel("mean image width (px)", color="#55A868")
    ax2.tick_params(axis="y", colors="#55A868")

    top = ax.get_ylim()[1]
    for w, note in [(4, "scanner\nchange"), (13, "scanner\nchange")]:
        ax.axvline(w - 0.5, ls=":", c="k", lw=0.9)
        ax.text(w + 0.1, top * 0.97, note, fontsize=7, va="top", ha="left")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title("Natural drift along the acquisition timeline: image width is an external "
                 "ground truth the detectors never see", fontsize=9)
    fig.tight_layout()
    png = os.path.join(FIGS, "temporal_drift.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)

    print("\nwindow   width(px)   TAE MMD2   BBSD MMD2")
    for i in range(n):
        print("%6d %10.0f %10.5f %10.5f"
              % (i + 1, width[i], res["TAE"]["stream_stats"][i], res["BBSD"]["stream_stats"][i]))
    for method in ["TAE", "BBSD"]:
        rho, p = spearmanr(res[method]["stream_stats"], dev)
        print("%s vs relative geometry change: rho=%+.3f p=%.4f" % (method, rho, p))


if __name__ == "__main__":
    main()
