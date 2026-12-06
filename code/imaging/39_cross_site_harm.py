"""Cross-site harm: does the model actually degrade on CheXpert?

The gamma ladder is detectable but harmless (see 38_drift_harm.py). This asks the
complementary question for the one shift that is unquestionably real: how much does
AUROC drop when the NIH-trained probe is applied to CheXpert?

Only findings whose definition overlaps between the two label sets can be used:
Atelectasis, Cardiomegaly, Consolidation, Pleural Effusion, Pneumonia,
Pneumothorax. CheXpert's uncertain labels (-1) are treated as negative, which is the
usual "U-Zeros" convention; this makes the comparison conservative in the sense that
label noise also lowers AUROC, and we cannot separate the two here.

Run:  python 39_cross_site_harm.py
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

# probe label -> CheXpert column
PAIRS = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural Effusion",
    "Consolidation": "Consolidation",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
}


def auc(scores, y):
    y = np.asarray(y).astype(int)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 20 or n0 < 20:
        return None, n1
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), n1


def main() -> None:
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    labels = [str(x) for x in ck["labels"]]

    nih = pd.read_csv(os.path.join(SPLIT, "test_syn.csv"))
    chx = pd.read_csv(os.path.join(HERE, "chexpert", "manifest.csv"))
    chx_probs = np.vstack([np.load(os.path.join(OUT, "chex_vectors.npz"), allow_pickle=True)["p_control_1.00"],
                           np.load(os.path.join(OUT, "chex_vectors.npz"), allow_pickle=True)["p_test_1.00"]])

    rows = []
    print("%-14s %10s %10s %10s" % ("finding", "NIH AUC", "CHX AUC", "delta"))
    for probe_name, chx_col in PAIRS.items():
        j = labels.index(probe_name)
        y_nih = nih["labels"].str.contains(probe_name, regex=False).to_numpy().astype(int)
        a_nih, _ = auc(V["p_test_syn"][:, j], y_nih)
        y_chx = pd.to_numeric(chx[chx_col], errors="coerce").fillna(0).clip(0, 1).to_numpy().astype(int)
        a_chx, n_pos = auc(chx_probs[:, j], y_chx)
        d = None if (a_nih is None or a_chx is None) else a_chx - a_nih
        rows.append({"finding": probe_name, "nih_auc": a_nih, "chexpert_auc": a_chx,
                     "delta": d, "chexpert_positives": n_pos})
        print("%-14s %10s %10s %10s"
              % (probe_name,
                 "-" if a_nih is None else "%.4f" % a_nih,
                 "-" if a_chx is None else "%.4f" % a_chx,
                 "-" if d is None else "%+.4f" % d))

    valid = [r for r in rows if r["delta"] is not None]
    macro_nih = float(np.mean([r["nih_auc"] for r in valid]))
    macro_chx = float(np.mean([r["chexpert_auc"] for r in valid]))
    print("\nmacro over %d overlapping findings: NIH %.4f -> CheXpert %.4f (%+.4f)"
          % (len(valid), macro_nih, macro_chx, macro_chx - macro_nih))

    with open(os.path.join(OUT, "cross_site_harm.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "macro_nih": macro_nih, "macro_chexpert": macro_chx}, fh, indent=2)

    lines = ["# Cross-site harm (NIH-trained probe applied to CheXpert)", "",
             "| finding | NIH AUROC | CheXpert AUROC | delta |", "|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %s |"
                     % (r["finding"],
                        "-" if r["nih_auc"] is None else "%.4f" % r["nih_auc"],
                        "-" if r["chexpert_auc"] is None else "%.4f" % r["chexpert_auc"],
                        "-" if r["delta"] is None else "%+.4f" % r["delta"]))
    lines += ["", "Macro over overlapping findings: %.4f -> %.4f (%+.4f)"
              % (macro_nih, macro_chx, macro_chx - macro_nih)]
    with open(os.path.join(HERE, "RESULTS_HARM_CROSS_SITE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote RESULTS_HARM_CROSS_SITE.md")


if __name__ == "__main__":
    main()
