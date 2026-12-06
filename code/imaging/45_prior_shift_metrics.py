"""What does label-prior shift actually harm?

AUROC is invariant to a change in prevalence by construction, so the "harm" of
label-prior drift cannot be read off an AUC. This computes the metrics that do
move — AUPRC, Brier score, and the confusion-matrix quantities at a fixed
operating threshold — as the Effusion prevalence is reweighted from its natural
4.3% to 25%.

The scores do not change (the pixels do not), only their weighting, so this is an
exact reweighting rather than a resampling, and the AUROC row doubles as a check
that nothing else moved.

Run:  python 45_prior_shift_metrics.py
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
TARGETS = [0.044, 0.06, 0.10, 0.15, 0.20, 0.25]


def auc(s, y):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def weighted_ap(s, y, w):
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * (1 - y))
    rec = tp / tp[-1]
    prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def main() -> None:
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    labels = [str(x) for x in ck["labels"]]
    j = labels.index("Effusion")

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y = df["labels"].str.contains("Effusion", regex=False).to_numpy().astype(int)
    s = V["p_test_syn"][:, j]
    prev = y.mean()

    # operating threshold fixed at 90% sensitivity in the natural population
    pos_scores = np.sort(s[y == 1])
    thr = pos_scores[int(round(0.10 * len(pos_scores)))]          # 10th percentile of positives

    rows = []
    for t in TARGETS:
        w1 = t / prev
        w0 = (1 - t) / (1 - prev)
        w = np.where(y == 1, w1, w0)
        w = w / w.sum()
        pred = (s >= thr).astype(int)
        tp = float(w[(pred == 1) & (y == 1)].sum())
        fp = float(w[(pred == 1) & (y == 0)].sum())
        fn = float(w[(pred == 0) & (y == 1)].sum())
        tn = float(w[(pred == 0) & (y == 0)].sum())
        rows.append({
            "prevalence": t,
            "auroc": auc(s, y),
            "auprc": weighted_ap(s, y, w),
            "brier": float((w * (s - y) ** 2).sum()),
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "ppv": tp / (tp + fp) if tp + fp else float("nan"),
            "npv": tn / (tn + fn) if tn + fn else float("nan"),
            "threshold": float(thr),
        })
        print("  prev %.3f  AUROC %.4f  AUPRC %.4f  Brier %.4f  PPV %.3f  NPV %.3f"
              % (t, rows[-1]["auroc"], rows[-1]["auprc"], rows[-1]["brier"],
                 rows[-1]["ppv"], rows[-1]["npv"]), flush=True)

    with open(os.path.join(OUT, "prior_shift_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"threshold": float(thr), "natural_prevalence": float(prev), "rows": rows}, fh, indent=2)

    lines = ["# Label-prior shift: what actually changes", "",
             f"Effusion scores on {len(y)} test images; threshold {thr:.3f} (90% sensitivity at "
             f"the natural prevalence {prev:.3f}); prevalence reweighted exactly.", "",
             "| prevalence | AUROC | AUPRC | Brier | sensitivity | specificity | PPV | NPV |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %.3f | %.4f | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f |"
                     % (r["prevalence"], r["auroc"], r["auprc"], r["brier"],
                        r["sensitivity"], r["specificity"], r["ppv"], r["npv"]))
    with open(os.path.join(HERE, "RESULTS_PRIOR_SHIFT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_PRIOR_SHIFT.md")


if __name__ == "__main__":
    main()
