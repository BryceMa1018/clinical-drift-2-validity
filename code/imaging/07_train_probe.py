"""Phase 0.3 鈥?linear probe on the frozen CXR-pretrained features.

Trains one logistic regression per pathology on the 1024-d DenseNet features of
the train split, then scores the control split. This is the classifier whose
outputs feed BBSD; using a probe trained only on ``train`` keeps control/test
clean (the backbone itself was pretrained on NIH, see the caveat in the report).

Run:  python 07_train_probe.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = r"D:\image_data_mjb"
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "xrv_features")
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "outputs")
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]
MIN_POS = 50


def auc(scores, y):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def labels_of(df):
    return np.array([[l in s.split("|") for l in LABELS] for s in df["labels"]], dtype=np.int8)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    Xtr = np.load(os.path.join(FEAT, "train_cls.npy"))
    Xct = np.load(os.path.join(FEAT, "control_cls.npy"))
    tr = pd.read_csv(os.path.join(SPLIT, "train.csv")).sort_values("patient_id").reset_index(drop=True)
    ct = pd.read_csv(os.path.join(SPLIT, "control.csv")).sort_values("patient_id").reset_index(drop=True)
    assert len(tr) == len(Xtr) and len(ct) == len(Xct)
    ytr, yct = labels_of(tr), labels_of(ct)

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr, Zct = (Xtr - mu) / sd, (Xct - mu) / sd

    rows, coefs, intercepts = [], [], []
    for j, lab in enumerate(LABELS):
        y = ytr[:, j]
        npos = int(y.sum())
        if npos < 10:
            coefs.append(None)
            intercepts.append(None)
            rows.append({"label": lab, "train_pos": npos, "auc": None, "note": "too few positives"})
            continue
        clf = LogisticRegression(max_iter=3000, C=0.003, solver="lbfgs")
        clf.fit(Ztr, y)
        p = clf.predict_proba(Zct)[:, 1]
        a = auc(p, yct[:, j]) if npos >= MIN_POS else float("nan")
        rows.append({
            "label": lab, "train_pos": npos,
            "auc": None if not np.isfinite(a) else round(a, 4),
            "control_pos": int(yct[:, j].sum()),
            "mean_pred": round(float(p.mean()), 4),
            "prevalence": round(float(yct[:, j].mean()), 4),
        })
        coefs.append(clf.coef_.ravel())
        intercepts.append(float(clf.intercept_[0]))

    usable = [r for r in rows if r["auc"] is not None]
    macro = float(np.mean([r["auc"] for r in usable])) if usable else float("nan")

    print("%-20s %6s %8s %8s %10s" % ("label", "pos", "AUC", "pred", "prevalence"))
    for r in rows:
        print("%-20s %6d %8s %8s %10s" % (
            r["label"], r["train_pos"],
            "-" if r["auc"] is None else "%.3f" % r["auc"],
            r.get("mean_pred", "-"), r.get("prevalence", "-")))
    print("\nmacro AUC over %d labels: %.4f  (previous CNN: 0.6345, zero-shot: 0.782)"
          % (len(usable), macro))

    np.savez(os.path.join(MODELS, "probe.npz"),
             mu=mu, sd=sd,
             W=np.array([c for c in coefs if c is not None], dtype=np.float32),
             b=np.array([c for c in intercepts if c is not None], dtype=np.float32),
             labels=np.array([r["label"] for r in rows if r["auc"] is not None]))
    with open(os.path.join(OUT, "probe_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"per_label": rows, "macro_auc": macro, "n_usable": len(usable)}, fh, indent=2)
    print("saved models/probe.npz and outputs/probe_metrics.json")


if __name__ == "__main__":
    main()
