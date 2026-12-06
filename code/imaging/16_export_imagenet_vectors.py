"""Leakage-free arm — fit the probe on ImageNet features and export vectors.

    p_*  = sigmoid(probe) on 512-d ImageNet features -> BBSD
    t_*  = the same 512-d features, z-scored on control -> TAE

C is chosen on a held-out slice of the train split, never on control or test.

Run:  python 16_export_imagenet_vectors.py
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
FEAT = os.path.join(HERE, "imagenet_features")
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "outputs")
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]
SETS = ["control", "test_syn", "test_gamma070", "test_gamma080", "test_gamma085",
        "test_gamma090", "test_gamma091", "test_gamma092", "test_gamma093",
        "test_gamma094", "test_gamma095"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]


def auc(s, y):
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1, n0 = int(y.sum()), len(y) - int(y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main() -> None:
    Xtr = np.load(os.path.join(FEAT, "train.npy"))
    Xct = np.load(os.path.join(FEAT, "control.npy"))
    tr = pd.read_csv(os.path.join(SPLIT, "train.csv")).sort_values("patient_id").reset_index(drop=True)
    ct = pd.read_csv(os.path.join(SPLIT, "control.csv")).sort_values("patient_id").reset_index(drop=True)
    ytr = np.array([[l in s.split("|") for l in LABELS] for s in tr["labels"]], dtype=np.int8)
    yct = np.array([[l in s.split("|") for l in LABELS] for s in ct["labels"]], dtype=np.int8)
    usable = [j for j in range(len(LABELS)) if ytr[:, j].sum() >= 50]
    print("train", Xtr.shape, "control", Xct.shape, "| usable labels", len(usable))

    # ---- pick C on a held-out slice of train
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xtr))
    k = int(0.8 * len(Xtr))
    tr_i, va_i = idx[:k], idx[k:]
    mu, sd = Xtr[tr_i].mean(0), Xtr[tr_i].std(0) + 1e-8
    Z = (Xtr - mu) / sd
    best_c, best_score = None, -1
    for C in C_GRID:
        aucs = []
        for j in usable:
            m = LogisticRegression(max_iter=3000, C=C).fit(Z[tr_i], ytr[tr_i, j])
            aucs.append(auc(m.predict_proba(Z[va_i])[:, 1], ytr[va_i, j]))
        score = float(np.mean(aucs))
        print("  C=%-6s val macro %.4f" % (C, score))
        if score > best_score:
            best_c, best_score = C, score
    print("chosen C =", best_c, "val macro", round(best_score, 4))

    # ---- refit on the full train split
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = (Xtr - mu) / sd
    Zc = (Xct - mu) / sd
    W, b, rows = [], [], []
    for j, lab in enumerate(LABELS):
        if ytr[:, j].sum() < 20:
            rows.append({"label": lab, "auc": None})
            continue
        m = LogisticRegression(max_iter=3000, C=best_c).fit(Z, ytr[:, j])
        p = m.predict_proba(Zc)[:, 1]
        a = auc(p, yct[:, j]) if j in usable else np.nan
        rows.append({"label": lab, "train_pos": int(ytr[:, j].sum()),
                     "auc": None if not np.isfinite(a) else round(float(a), 4),
                     "mean_pred": round(float(p.mean()), 4),
                     "prevalence": round(float(yct[:, j].mean()), 4)})
        W.append(m.coef_.ravel())
        b.append(float(m.intercept_[0]))

    macro = float(np.nanmean([r["auc"] for r in rows if r["auc"] is not None]))
    print("\n%-20s %6s %8s %8s %10s" % ("label", "pos", "AUC", "pred", "prevalence"))
    for r in rows:
        print("%-20s %6s %8s %8s %10s" % (r["label"], r.get("train_pos", "-"),
                                          r["auc"], r.get("mean_pred", "-"), r.get("prevalence", "-")))
    print("\nmacro AUC (leakage-free arm): %.4f   [CXR-pretrained arm: 0.7695]" % macro)

    np.savez(os.path.join(MODELS, "probe_imagenet.npz"), mu=mu, sd=sd,
             W=np.array(W, dtype=np.float32), b=np.array(b, dtype=np.float32),
             labels=np.array([r["label"] for r in rows if r["auc"] is not None]))

    # ---- export vectors
    out = {}
    tae_mu = tae_sd = None
    for name in SETS:
        X = np.load(os.path.join(FEAT, f"{name}.npy"))
        out[f"p_{name}"] = (1.0 / (1.0 + np.exp(-(((X - mu) / sd) @ np.array(W).T + np.array(b))))).astype(np.float32)
        if tae_mu is None:
            tae_mu, tae_sd = X.mean(0), X.std(0) + 1e-8
        out[f"t_{name}"] = ((X - tae_mu) / tae_sd).astype(np.float32)
    np.savez_compressed(os.path.join(OUT, "vectors_in.npz"), **out)
    with open(os.path.join(OUT, "probe_imagenet_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"per_label": rows, "macro_auc": macro, "C": best_c}, fh, indent=2)
    print("saved models/probe_imagenet.npz and outputs/vectors_in.npz")


if __name__ == "__main__":
    main()
