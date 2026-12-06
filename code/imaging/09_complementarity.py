"""Phase 2 summary — the complementarity matrix.

Three drift regimes x three detectors. The point of the figure is the two
off-diagonal cells:

    mild acquisition drift :: TAE fires, BBSD does not
    label-prior drift      :: BBSD fires, TAE does not

Run:  python 09_complementarity.py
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

CASES = [
    ("gamma070", "strong acquisition (gamma 0.70)", "xrv_"),
    ("gamma090", "mild acquisition (gamma 0.90)", "xrv_"),
    ("label", "label prior 4% -> 25%", "ls_"),
]
METHODS = [("TAE", "TAE", "xrv_TAE_gamma070.json", "#4C72B0"),
           ("BBSD", "BBSD", "xrv_BBSD_gamma070.json", "#C44E52"),
           ("JOINT", "TAE+BBSD", "xrv_JOINT_joint_gamma070.json", "#8172B2")]
ONSET = 5


def path_for(prefix: str, method: str, case: str) -> str:
    if case == "label":
        name = {"TAE": "TAE", "BBSD": "BBSD", "JOINT": "JOINT_joint"}[method]
        return os.path.join(OUT, f"ls_{name}.json")
    name = {"TAE": "TAE", "BBSD": "BBSD", "JOINT": "JOINT_joint"}[method]
    return os.path.join(OUT, f"{prefix}{name}_{case}.json")


def main() -> None:
    os.makedirs(FIGS, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), dpi=150,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    for ax, (case, title, prefix) in zip(axes[:3], CASES):
        for method, label, _, color in METHODS:
            d = json.load(open(path_for(prefix, method, case), encoding="utf-8"))
            s = np.array(d["stream_stats"], dtype=float)
            ax.plot(np.arange(1, len(s) + 1), s, "-o", ms=3, lw=1.3, color=color, label=label)
            spc = d["spc_drift"]
            rows.append({"case": case, "method": method, "mmd2": d["discrete"]["mmd2"],
                         "p": d["discrete"]["p_value"], "alarm": spc["alarm_window"],
                         "delay": spc["delay"]})
        ax.axvline(ONSET + 0.5, ls="--", c="k", lw=0.9)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("monitoring window")
        ax.set_ylabel("MMD$^2$" if ax is axes[0] else "")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    # ---- matrix of "alarm window" (0 = never)
    ax = axes[3]
    ax.axis("off")
    grid = np.full((len(CASES), len(METHODS)), np.nan)
    for i, (case, _, _) in enumerate(CASES):
        for j, (method, _, _, _) in enumerate(METHODS):
            r = next(x for x in rows if x["case"] == case and x["method"] == method)
            grid[i, j] = 0 if r["alarm"] is None else r["alarm"]
    ax.imshow(np.where(np.isnan(grid), 12, grid), cmap="RdYlGn_r", vmin=0, vmax=12, aspect="auto")
    for i in range(len(CASES)):
        for j in range(len(METHODS)):
            r = next(x for x in rows if x["case"] == CASES[i][0] and x["method"] == METHODS[j][0])
            txt = "—" if r["alarm"] is None else f"w{r['alarm']}\nΔ{r['delay']}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="black" if r["alarm"] is None else "white")
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([m[1] for m in METHODS], fontsize=8)
    ax.set_yticks(range(len(CASES)))
    ax.set_yticklabels(["strong\nacquisition", "mild\nacquisition", "label\nprior"], fontsize=8)
    ax.set_title("(d) alarm window / delay", fontsize=9)

    fig.suptitle("Complementarity: neither detector dominates across drift regimes", fontsize=10, y=1.02)
    fig.tight_layout()
    png = os.path.join(FIGS, "complementarity.png")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)

    lines = ["# Complementarity matrix (no retraining, same model)", "",
             "| drift | TAE | BBSD | TAE+BBSD |", "|---|---|---|---|"]
    for case, title, _ in CASES:
        cells = []
        for method, label, _, _ in METHODS:
            r = next(x for x in rows if x["case"] == case and x["method"] == method)
            cells.append("—" if r["alarm"] is None else f"w{r['alarm']} (delay {r['delay']})")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "`w6` = first alarm window; delay = alarm - 6; `—` = no alarm.", "",
              "MMD² (discrete test):"]
    lines += [""] + ["| drift | TAE | BBSD | TAE+BBSD |", "|---|---|---|---|"]
    for case, title, _ in CASES:
        cells = [f"{next(x for x in rows if x['case'] == case and x['method'] == m)['mmd2']:.4f}"
                 for m, _, _, _ in METHODS]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    with open(os.path.join(HERE, "RESULTS_COMPLEMENTARITY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", png)


if __name__ == "__main__":
    main()
