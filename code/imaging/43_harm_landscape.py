"""Distance versus harm, across six kinds of shift.

x: MMD^2 between the reference and the shifted stream.
y: change in macro AUROC on the same images.

Three families are plotted together:
  * the gamma ladder          — distance grows over three orders of magnitude, no harm
  * four non-intensity ops     — large distances, small harm
  * the cross-site shift       — the smallest distance of the real shifts, the largest harm

Run:  python 43_harm_landscape.py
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


def main() -> None:
    dose = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    harm = json.load(open(os.path.join(OUT, "drift_harm.json"), encoding="utf-8"))
    ops = json.load(open(os.path.join(OUT, "operator_harm.json"), encoding="utf-8"))["records"]
    chx_raw = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["cross_site"]
    ch = json.load(open(os.path.join(OUT, "cross_site_harm.json"), encoding="utf-8"))

    base = harm[0]["macro_auroc"]
    cross_d = ch["macro_chexpert"] - ch["macro_nih"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, sharey=True)
    for ax, (method, color) in zip(axes, (("TAE", "#4C72B0"), ("BBSD", "#C44E52"))):
        # gamma ladder
        gx, gy = [], []
        for h in harm:
            g = h["gamma"]
            m = np.mean([x["mmd2"] for x in dose
                         if x["method"] == method and abs(x["gamma"] - g) < 1e-9])
            gx.append(max(m, 2e-5))
            gy.append(h["macro_auroc"] - base)
        ax.plot(gx, gy, marker="o", ms=5, lw=1.5, color=color)
        ax.annotate("γ=0.70", (gx[-1], gy[-1]), textcoords="offset points", xytext=(6, -10),
                    fontsize=7, color=color)

        # operators
        ox, oy = [], []
        offs = {"jpeg": (8, -12), "down": (-34, 8), "blur": (8, 7), "noise": (8, 5)}
        for op in ["jpeg", "down", "blur", "noise"]:
            r = next(x for x in ops if x["operator"] == op and x["method"] == method)
            ox.append(r["mmd2"])
            oy.append(r["delta_macro"])
            ax.annotate(op, (r["mmd2"], r["delta_macro"]), textcoords="offset points",
                        xytext=offs[op], fontsize=7.5)
        ax.scatter(ox, oy, marker="D", s=55, color="#555555", zorder=4)

        # cross-site
        ax.scatter([chx_raw[method]["mmd2"]], [cross_d], marker="*", s=300, color="black",
                   zorder=6)
        ax.annotate("CheXpert", (chx_raw[method]["mmd2"], cross_d), textcoords="offset points",
                    xytext=(10, -3), fontsize=8)

        ax.axhline(0, ls="--", lw=1, color="gray")
        ax.set_xscale("log")
        ax.set_xlabel(r"shift size  (MMD$^2$, log scale)")
        ax.set_title(method, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(-0.19, 0.04)
        ax.text(0.02, 0.97, "● gamma ladder\n◆ other operators\n★ cross-site",
                transform=ax.transAxes, fontsize=7.5, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9))

    axes[0].set_ylabel(r"$\Delta$ macro AUROC caused by the shift")
    fig.suptitle("Drift distance does not rank harm: the most damaging shift is the closest one, "
                 "and a far larger one barely scratches the model", fontsize=9.5)
    fig.tight_layout()
    png = os.path.join(FIGS, "fig7_harm.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)

    print("\n%-10s %12s %12s %12s" % ("shift", "MMD2 TAE", "MMD2 BBSD", "dAUROC"))
    for h in harm:
        if h["gamma"] in (0.90, 0.70):
            t = np.mean([x["mmd2"] for x in dose if x["method"] == "TAE" and x["gamma"] == h["gamma"]])
            b = np.mean([x["mmd2"] for x in dose if x["method"] == "BBSD" and x["gamma"] == h["gamma"]])
            print("%-10s %12.5f %12.5f %+12.4f"
                  % ("gamma %.2f" % h["gamma"], t, b, h["macro_auroc"] - base))
    for op in ["jpeg", "down", "blur", "noise"]:
        t = next(x for x in ops if x["operator"] == op and x["method"] == "TAE")
        b = next(x for x in ops if x["operator"] == op and x["method"] == "BBSD")
        print("%-10s %12.5f %12.5f %+12.4f" % (op, t["mmd2"], b["mmd2"], t["delta_macro"]))
    print("%-10s %12.5f %12.5f %+12.4f"
          % ("CheXpert", chx_raw["TAE"]["mmd2"], chx_raw["BBSD"]["mmd2"], cross_d))


if __name__ == "__main__":
    main()
