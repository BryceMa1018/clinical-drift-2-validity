"""Does the drift we detect actually harm the model?

A drift monitor is only worth deploying if the drift it fires on degrades the
model. This computes AUROC per finding at every gamma level, using the probabilities
already exported, and compares the harm curve with the detection curve.

If AUROC is flat while detection rises, the monitor is firing on something that does
not matter — which would be a finding in itself, and one a clinical reviewer will
look for.

Run:  python 38_drift_harm.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")

LEVELS = [("1.00", "test_syn"), ("0.95", "test_gamma095"), ("0.94", "test_gamma094"),
          ("0.93", "test_gamma093"), ("0.92", "test_gamma092"), ("0.91", "test_gamma091"),
          ("0.90", "test_gamma090"), ("0.85", "test_gamma085"), ("0.80", "test_gamma080"),
          ("0.70", "test_gamma070")]


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 20 or n0 < 20:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    labels = [str(x) for x in ck["labels"]]
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv"))
    y_all = np.stack([df["labels"].str.contains(name, regex=False).to_numpy().astype(int)
                      for name in labels], axis=1)

    rows = []
    for gname, key in LEVELS:
        probs = V[f"p_{key}"]
        per = {}
        for j, name in enumerate(labels):
            a = auc(probs[:, j], y_all[:, j])
            per[name] = a
        valid = [v for v in per.values() if v is not None]
        rows.append({"gamma": float(gname), "macro_auroc": float(np.mean(valid)),
                     "effusion": per.get("Effusion"), "per_label": per})
        print("  gamma %.2f  macro %.4f  Effusion %s"
              % (float(gname), np.mean(valid),
                 "n/a" if per.get("Effusion") is None else "%.4f" % per["Effusion"]), flush=True)

    base = rows[0]
    print("\n%-6s %10s %10s %12s %12s" % ("gamma", "macro", "Effusion", "d_macro", "d_Effusion"))
    for r in rows:
        dm = r["macro_auroc"] - base["macro_auroc"]
        de = (r["effusion"] - base["effusion"]) if r["effusion"] and base["effusion"] else float("nan")
        print("%-6.2f %10.4f %10.4f %+12.4f %+12.4f"
              % (r["gamma"], r["macro_auroc"], r["effusion"] or float("nan"), dm, de))

    with open(os.path.join(OUT, "drift_harm.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)

    lines = ["# Does the detected drift harm the model?", "",
             "AUROC on the same 3,000 images, before and after the gamma transform.", "",
             "| gamma | macro AUROC | Δ vs clean | Effusion AUROC | Δ vs clean |",
             "|---|---|---|---|---|"]
    for r in rows:
        dm = r["macro_auroc"] - base["macro_auroc"]
        de = (r["effusion"] - base["effusion"]) if r["effusion"] and base["effusion"] else float("nan")
        lines.append("| %.2f | %.4f | %+.4f | %.4f | %+.4f |"
                     % (r["gamma"], r["macro_auroc"], dm, r["effusion"], de))
    with open(os.path.join(HERE, "RESULTS_HARM.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_HARM.md")


if __name__ == "__main__":
    main()
