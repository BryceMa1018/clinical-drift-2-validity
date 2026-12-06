"""Spot check: are plain ImageNet features (no CXR pretraining, no leakage) usable?

Extracts ResNet-18 / ResNet-50 penultimate features for a subset of train+control,
fits one logistic regression for Effusion and reports AUC. If this clears ~0.70 we
have a leakage-free arm for the paper.

Run:  python 14_spotcheck_imagenet.py [--arch resnet18] [--n-train 2000] [--n-control 600]
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression

ROOT = r"D:\image_data_mjb"
DATA = os.path.join(ROOT, "analysis", "nih_data")
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def auc(scores, y):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def build(arch: str):
    import torchvision.models as M
    net = getattr(M, arch)(weights="IMAGENET1K_V1" if arch != "resnet50" else "IMAGENET1K_V2")
    net.fc = nn.Identity()
    net.eval()
    return net


@torch.no_grad()
def extract(net, df, folder, size=224, batch=32):
    out = []
    for start in range(0, len(df), batch):
        chunk = df.iloc[start:start + batch]
        batch_arr = np.zeros((len(chunk), 3, size, size), dtype=np.float32)
        for k, name in enumerate(chunk["image"]):
            im = Image.open(os.path.join(DATA, folder, name)).convert("L").resize((size, size), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32) / 255.0
            batch_arr[k] = np.stack([a, a, a])
        x = torch.from_numpy(batch_arr)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        out.append(net(x).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-control", type=int, default=600)
    args = ap.parse_args()

    torch.set_num_threads(16)
    t0 = time.time()
    net = build(args.arch)
    print("loaded", args.arch, "in %.0fs" % (time.time() - t0), flush=True)

    tr = pd.read_csv(os.path.join(SPLIT, "train.csv")).sort_values("patient_id").reset_index(drop=True)
    ct = pd.read_csv(os.path.join(SPLIT, "control.csv")).sort_values("patient_id").reset_index(drop=True)
    tr = tr.sample(args.n_train, random_state=0).reset_index(drop=True)
    ct = ct.head(args.n_control).reset_index(drop=True)

    Xtr = extract(net, tr, "train")
    print("train features", Xtr.shape, "%.0fs" % (time.time() - t0), flush=True)
    Xct = extract(net, ct, "control")
    print("control features", Xct.shape, "%.0fs" % (time.time() - t0), flush=True)

    ytr = np.array([int("Effusion" in s.split("|")) for s in tr["labels"]])
    yct = np.array([int("Effusion" in s.split("|")) for s in ct["labels"]])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=3000, C=0.01).fit((Xtr - mu) / sd, ytr)
    p = clf.predict_proba((Xct - mu) / sd)[:, 1]
    print("\nEffusion  train n=%d (pos %d)  control n=%d (pos %d)"
          % (len(tr), ytr.sum(), len(ct), yct.sum()))
    print("AUC = %.3f   mean pred %.3f vs prevalence %.3f"
          % (auc(p, yct), p.mean(), yct.mean()))
    print("reference: CNN-from-scratch 0.74 | CXR-pretrained 0.902 (but leaked)")


if __name__ == "__main__":
    main()
