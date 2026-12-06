"""Phase 0 spot check — is a CXR-pretrained backbone good enough to build on?

Runs TorchXRayVision's DenseNet-121 (trained on NIH + CheXpert + MIMIC etc.)
*zero-shot* over N control images and reports per-label AUC. No training.

If the zero-shot numbers are already near the CNN we trained for 40 minutes,
a linear probe on these features will clear the 0.78 acceptance bar easily.

Run:  python 00_spotcheck_xrv.py [--n 300]
"""

from __future__ import annotations

import os

# torch and numpy/sklearn bundle different OpenMP runtimes; without this the
# process aborts with "OMP: Error #15" as soon as both are loaded.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
DATA = os.path.join(ROOT, "analysis", "nih_data")
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]


def auc(scores, y):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--weights", default="densenet121-res224-all")
    args = ap.parse_args()

    import torch
    import torchxrayvision as xrv

    torch.set_num_threads(16)
    t0 = time.time()
    model = xrv.models.DenseNet(weights=args.weights)
    model.eval()
    print("loaded", args.weights, "in %.0fs" % (time.time() - t0), flush=True)
    print("model pathologies:", model.pathologies)

    df = pd.read_csv(os.path.join(SPLIT, "control.csv")).sort_values("patient_id").reset_index(drop=True)
    df = df.head(args.n).reset_index(drop=True)
    y = np.array([[l in s.split("|") for l in LABELS] for s in df["labels"]])

    X = np.zeros((len(df), 1, 224, 224), dtype=np.float32)
    for i, name in enumerate(df["image"]):
        im = Image.open(os.path.join(DATA, "control", name)).convert("L").resize((224, 224), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        a = xrv.datasets.normalize(a, 255)          # -> [-1024, 1024]
        X[i, 0] = a

    torch.set_num_threads(16)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + 32]))).numpy())
    P = np.concatenate(out)

    print("\n%-20s %6s %8s %8s" % ("label", "pos", "AUC", "xrv idx"))
    aucs = []
    for j, lab in enumerate(LABELS):
        if lab not in model.pathologies:
            print("%-20s  (not in model output)" % lab)
            continue
        k = model.pathologies.index(lab)
        a = auc(P[:, k], y[:, j])
        aucs.append(a)
        print("%-20s %6d %8.3f %8d" % (lab, int(y[:, j].sum()), a, k))
    print("\nmacro AUC over the 12 trainable labels: %.3f  (%.0fs)"
          % (float(np.nanmean([a for a in aucs])), time.time() - t0))
    print("prevalence in this sample: %.3f" % y[:, 2].mean())
    print("mean predicted Effusion  : %.3f" % P[:, model.pathologies.index("Effusion")].mean())


if __name__ == "__main__":
    main()
