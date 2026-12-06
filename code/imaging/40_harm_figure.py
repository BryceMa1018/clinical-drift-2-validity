"""Drift distance does not rank harm.

x: MMD^2 of the shift.  y: change in macro AUROC caused by the same shift.
The gamma ladder walks from 0 to a large distance with no harm at all; the
cross-site point sits at a comparable distance and costs 16 AUROC points.

Run:  python 40_harm_figure.py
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
    cross = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))["cross_site"]
    ch = json.load(open(os.path.join(OUT, "cross_site_harm.json"), encoding="utf-8"))

    base = harm[0]["macro_auroc"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=150, sharey=True)
    for ax, (method, color) in zip(axes, (("TAE", "#4C72B0"), ("BBSD", "#C44E52"))):
        xs, ys, labels = [], [], []
        for h in harm:
            g = h["gamma"]
            m = np.mean([x["mmd2"] for x in dose if x["method"] == method and abs(x["gamma"] - g) < 1e-9])
            xs.append(max(m, 1e-5))
            ys.append(h["macro_auroc"] - base)
            labels.append(f"{g:.2f}")
        ax.plot(xs, ys, marker="o", ms=6, lw=1.6, color=color, label="gamma ladder (NIH)")
        for x, y, lab in zip(xs, ys, labels):
            if lab in ("1.00", "0.90", "0.70"):
                ax.annotate(f"γ={lab}", (x, y), textcoords="offset points", xytext=(6, 6),
                            fontsize=7, color=color)

        cx = cross[method]["mmd2"]
        cy = ch["macro_chexpert"] - ch["macro_nih"]
        ax.scatter([cx], [cy], marker="*", s=260, color="black", zorder=5,
                   label="cross-site (NIH → CheXpert)")
        ax.annotate("CheXpert", (cx, cy), textcoords="offset points", xytext=(10, -4),
                    fontsize=8)

        ax.axhline(0, ls="--", lw=1, color="gray")
        ax.set_xscale("log")
        ax.set_xlabel(r"shift size  (MMD$^2$, log scale)")
        ax.set_title(f"{method}", fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(-0.20, 0.05)
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel(r"$\Delta$ macro AUROC caused by the shift")

    fig.suptitle("The same distribution distance means nothing or everything: "
                 "drift magnitude does not rank model harm", fontsize=9.5)
    fig.tight_layout()
    png = os.path.join(FIGS, "fig7_harm.png")
    fig.savefig(png, bbox_inches="tight")
    print("wrote", png)
    print("gamma 0.70 : TAE MMD2 %.5f  BBSD MMD2 %.5f  dAUROC %+.4f"
          % (xs[0] if False else np.mean([x["mmd2"] for x in dose if x["method"] == "TAE" and x["gamma"] == 0.70]),
             np.mean([x["mmd2"] for x in dose if x["method"] == "BBSD" and x["gamma"] == 0.70]),
             harm[-1]["macro_auroc"] - base))
    print("CheXpert   : TAE MMD2 %.5f  BBSD MMD2 %.5f  dAUROC %+.4f"
          % (cross["TAE"]["mmd2"], cross["BBSD"]["mmd2"], cy))


if __name__ == "__main__":
    main()
