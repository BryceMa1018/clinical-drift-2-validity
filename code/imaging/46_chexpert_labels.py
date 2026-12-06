"""CheXpert label comparability — the reviewer's main external-validity concern.

Reports, for every finding that exists in both datasets: how many patients are
positive in each cohort, how many are flagged uncertain in CheXpert, and how the
cross-site AUROC changes under the three standard uncertainty policies
(U-Zeros, U-Ones, and dropping uncertain patients).

The point is to show how much of the AUROC drop could plausibly be label policy
rather than image domain.

Run:  python 46_chexpert_labels.py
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

PAIRS = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly",
         "Effusion": "Pleural Effusion", "Consolidation": "Consolidation",
         "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax"}


def auc(s, y):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 10 or n0 < 10:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    labels = [str(x) for x in ck["labels"]]
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    C = np.load(os.path.join(OUT, "chex_vectors.npz"), allow_pickle=True)
    chx_probs = np.vstack([C["p_control_1.00"], C["p_test_1.00"]])

    nih = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    chx = pd.read_csv(os.path.join(HERE, "chexpert", "manifest.csv"))

    rows = []
    for probe_name, col in PAIRS.items():
        j = labels.index(probe_name)
        y_nih = nih["labels"].str.contains(probe_name, regex=False).to_numpy().astype(int)
        raw = pd.to_numeric(chx[col], errors="coerce")
        v = raw.to_numpy()
        pos_z = int((v == 1).sum())
        pos_o = int(((v == 1) | (v == -1)).sum())
        neg = int((v == 0).sum())
        unc = int((v == -1).sum())

        a_nih = auc(V["p_test_syn"][:, j], y_nih)

        y_z = np.where(v == 1, 1, 0)
        a_z = auc(chx_probs[:, j], y_z)

        y_o = np.where((v == 1) | (v == -1), 1, 0)
        a_o = auc(chx_probs[:, j], y_o)

        keep = (v == 1) | (v == 0)
        a_d = auc(chx_probs[keep, j], np.where(v[keep] == 1, 1, 0)) if keep.sum() > 50 else None

        rows.append({"finding": probe_name, "chexpert_column": col,
                     "nih_n": len(y_nih), "nih_pos": int(y_nih.sum()),
                     "nih_prev": float(y_nih.mean()),
                     "chx_n": len(raw), "chx_pos_uz": pos_z, "chx_pos_uo": pos_o,
                     "chx_neg": neg, "chx_uncertain": unc,
                     "chx_prev_uz": pos_z / len(raw), "chx_prev_uo": pos_o / len(raw),
                     "auroc_nih": a_nih, "auroc_uz": a_z, "auroc_uo": a_o,
                     "auroc_drop_uncertain": a_d})
        print("  %-14s NIH %.3f (%.2f%%)  CHX U0 %.3f (%.2f%%)  U1 %.3f (%.2f%%)  drop %.3f  unc %d"
              % (probe_name, a_nih or float("nan"), 100 * y_nih.mean(),
                 a_z or float("nan"), 100 * pos_z / len(raw),
                 a_o or float("nan"), 100 * pos_o / len(raw),
                 a_d if a_d is not None else float("nan"), unc), flush=True)

    with open(os.path.join(OUT, "chexpert_labels.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)

    lines = ["# CheXpert label comparability and uncertainty-policy sensitivity", "",
             "| finding | NIH n (pos, prev) | CHX U-Zeros prev | CHX U-Ones prev | uncertain | "
             "AUROC NIH | AUROC U0 | AUROC U1 | AUROC drop-uncertain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %d (%.2f%%) | %.2f%% | %.2f%% | %d | %.3f | %.3f | %.3f | %s |"
                     % (r["finding"], r["nih_pos"], 100 * r["nih_prev"],
                        100 * r["chx_prev_uz"], 100 * r["chx_prev_uo"], r["chx_uncertain"],
                        r["auroc_nih"], r["auroc_uz"], r["auroc_uo"],
                        "n/a" if r["auroc_drop_uncertain"] is None else "%.3f" % r["auroc_drop_uncertain"]))
    with open(os.path.join(HERE, "RESULTS_CHEXPERT_LABELS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_CHEXPERT_LABELS.md")


if __name__ == "__main__":
    main()
