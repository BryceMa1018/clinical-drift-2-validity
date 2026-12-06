"""Patient-level bootstrap confidence intervals for the AUROC changes.

The harm numbers in the draft are point estimates. Because every synthetic shift is
applied to the *same* images, the comparison is paired: a patient contributes a
score under the clean condition and under the shifted condition, and a valid
interval must resample patients, not images, and must keep the two conditions
together. The cross-site comparison is not paired (different cohorts), so it gets an
independent two-sample bootstrap instead.

Run:  python 44_bootstrap_auroc.py [--reps 1000]
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")
FEAT = os.path.join(HERE, "imagenet_features")

GAMMAS = [("1.00", "test_syn"), ("0.95", "test_gamma095"), ("0.92", "test_gamma092"),
          ("0.91", "test_gamma091"), ("0.90", "test_gamma090"), ("0.85", "test_gamma085"),
          ("0.80", "test_gamma080"), ("0.70", "test_gamma070")]
OPS = ["jpeg", "down", "blur", "noise"]
CROSS_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Consolidation",
                "Pneumonia", "Pneumothorax"]
CHX_COL = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly",
           "Effusion": "Pleural Effusion", "Consolidation": "Consolidation",
           "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax"}


def fast_auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 15 or n0 < 15:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro_auc(probs: np.ndarray, Y: np.ndarray, idx: np.ndarray) -> float:
    vals = [fast_auc(probs[idx, j], Y[idx, j]) for j in range(Y.shape[1])]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    labels = [str(x) for x in ck["labels"]]
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    Y = np.stack([df["labels"].str.contains(n, regex=False).to_numpy().astype(int)
                  for n in labels], axis=1)
    pid = df["patient_id"].to_numpy()

    # cluster index per patient (several images per patient are impossible here —
    # one study per patient — but keep the general form)
    uniq, cidx = np.unique(pid, return_inverse=True)
    clusters = [np.where(cidx == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(2026)

    base = V["p_test_syn"]
    base_auc = None
    results = []

    # ---- paired bootstrap over patients, each synthetic condition
    conds = [(f"gamma {g}", key) for g, key in GAMMAS if g != "1.00"] + \
            [(f"op {o}", f"test_op_{o}") for o in OPS]
    for name, key in conds:
        if f"p_{key}" in V.files:
            shifted = V[f"p_{key}"]
        else:
            X = np.load(os.path.join(FEAT, f"{key}.npy"))
            shifted = (1.0 / (1.0 + np.exp(-(((X - ck["mu"]) / ck["sd"]) @ ck["W"].T + ck["b"])))).astype(np.float32)
        point = macro_auc(shifted, Y, np.arange(len(Y))) - macro_auc(base, Y, np.arange(len(Y)))
        deltas = []
        for _ in range(args.reps):
            pick = rng.integers(0, len(clusters), len(clusters))
            idx = np.concatenate([clusters[k] for k in pick])
            deltas.append(macro_auc(shifted, Y, idx) - macro_auc(base, Y, idx))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        results.append({"shift": name, "delta": point, "lo": float(lo), "hi": float(hi),
                        "paired": True})
        print("  %-10s dAUROC %+.4f  95%% CI [%+.4f, %+.4f]" % (name, point, lo, hi), flush=True)

    # ---- cross-site: unpaired bootstrap, common labels only
    cols = [labels.index(n) for n in CROSS_LABELS]
    chx = pd.read_csv(os.path.join(HERE, "chexpert", "manifest.csv"))
    C = np.load(os.path.join(OUT, "chex_vectors.npz"), allow_pickle=True)
    chx_probs = np.vstack([C["p_control_1.00"], C["p_test_1.00"]])[:, cols]
    chx_Y = np.stack([pd.to_numeric(chx[CHX_COL[n]], errors="coerce").fillna(0).clip(0, 1)
                      .to_numpy().astype(int) for n in CROSS_LABELS], axis=1)
    nih_probs, nih_Y = base[:, cols], Y[:, [labels.index(n) for n in CROSS_LABELS]]

    point = macro_auc(chx_probs, chx_Y, np.arange(len(chx_Y))) - \
        macro_auc(nih_probs, nih_Y, np.arange(len(nih_Y)))
    deltas = []
    for _ in range(args.reps):
        a = rng.integers(0, len(nih_Y), len(nih_Y))
        b = rng.integers(0, len(chx_Y), len(chx_Y))
        deltas.append(macro_auc(chx_probs, chx_Y, b) - macro_auc(nih_probs, nih_Y, a))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    results.append({"shift": "CheXpert (cross-site)", "delta": point,
                    "lo": float(lo), "hi": float(hi), "paired": False})
    print("  %-10s dAUROC %+.4f  95%% CI [%+.4f, %+.4f]  (unpaired, %d common labels)"
          % ("CheXpert", point, lo, hi, len(CROSS_LABELS)))

    with open(os.path.join(OUT, "auroc_bootstrap.json"), "w", encoding="utf-8") as fh:
        json.dump({"reps": args.reps, "results": results}, fh, indent=2)

    lines = ["# AUROC change with patient-level bootstrap CIs", "",
             f"{args.reps} bootstrap resamples; paired where the same images are used.",
             "", "| shift | delta macro AUROC | 95% CI |", "|---|---|---|"]
    for r in results:
        lines.append("| %s | %+.4f | [%+.4f, %+.4f] |" % (r["shift"], r["delta"], r["lo"], r["hi"]))
    with open(os.path.join(HERE, "RESULTS_BOOTSTRAP.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_BOOTSTRAP.md")


if __name__ == "__main__":
    main()
