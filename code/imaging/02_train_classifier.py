"""Step 2 — train the 14-label classifier on the train split.

Input is a 128x128 random crop out of the 160px cache (translation augmentation
for free), with horizontal flip. Loss is BCE-with-logits over the 14 labels.

The model is saved together with its per-epoch control macro-AUROC, so the
"good on train / mediocre on control" behaviour the experiment needs is recorded.

Run:  python 02_train_classifier.py [--epochs 12] [--benchmark]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "models")
CROP = 128
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]
MIN_POS = 50


def labels_of(df):
    return np.array([[l in s.split("|") for l in LABELS] for s in df["labels"]],
                    dtype=np.float32)


def conv_bn(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, n_out=14):
        super().__init__()
        self.features = nn.Sequential(conv_bn(1, 32), conv_bn(32, 64), conv_bn(64, 128),
                                      conv_bn(128, 192), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(192, n_out))

    def forward(self, x, return_emb=False):
        f = self.features(x)
        if return_emb:
            return self.head(f), torch.flatten(f, 1)
        return self.head(f)


def auc(scores, y):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def predict(model, X, y, batch=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).float().unsqueeze(1) / 255.0
        out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(16)
    os.makedirs(OUT, exist_ok=True)
    import pandas as pd

    Xtr = np.load(os.path.join(CACHE, "train.npy"))
    Xct = np.load(os.path.join(CACHE, "control.npy"))
    tr = pd.read_csv(os.path.join(CACHE, "names_train.csv"))
    ct = pd.read_csv(os.path.join(CACHE, "names_control.csv"))
    ytr, yct = labels_of(tr), labels_of(ct)
    print("train", Xtr.shape, "control", Xct.shape, "| pos", dict(zip(LABELS, ytr.sum(0).astype(int))))

    usable = [j for j in range(len(LABELS)) if ytr[:, j].sum() >= MIN_POS]
    print("macro-AUROC labels:", [LABELS[j] for j in usable])

    model = SmallCNN()
    pos = ytr.sum(0)
    pos_weight = torch.tensor(np.clip((len(ytr) - pos) / np.maximum(pos, 1), 1.0, 20.0), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    n = len(Xtr)
    best, log = -1.0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) < 8:
                continue
            # random 128 crop + horizontal flip
            ox = np.random.randint(0, 160 - CROP + 1, len(idx))
            oy = np.random.randint(0, 160 - CROP + 1, len(idx))
            crops = np.stack([Xtr[j, y:y + CROP, x:x + CROP] for j, y, x in zip(idx, oy, ox)])
            flip = np.random.rand(len(idx)) < 0.5
            crops[flip] = crops[flip, :, ::-1]
            xb = torch.from_numpy(crops).float().unsqueeze(1) / 255.0
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        dt = time.time() - t0
        if args.benchmark:
            print("epoch 1 benchmark: %.1f s" % dt)
            return
        p = predict(model, Xct, yct)
        macro = float(np.mean([auc(p[:, j], yct[:, j]) for j in usable]))
        ptr = predict(model, Xtr[:2000], ytr[:2000])
        macro_tr = float(np.mean([auc(ptr[:, j], ytr[:2000, j]) for j in usable]))
        print("epoch %2d  loss %.4f  train-macro %.4f  control-macro %.4f  (%.0fs)"
              % (ep, tot / n, macro_tr, macro, dt), flush=True)
        log.append({"epoch": ep, "loss": tot / n, "train_macro_auc": macro_tr,
                    "control_macro_auc": macro})
        if macro > best:
            best = macro
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "control_macro_auc": macro, "size": CROP}, os.path.join(OUT, "classifier.pt"))

    print("best control macro-AUROC %.4f" % best)
    with open(os.path.join(OUT, "classifier_log.json"), "w", encoding="utf-8") as fh:
        json.dump({"log": log, "best": best, "labels": LABELS, "usable": usable}, fh, indent=2)


if __name__ == "__main__":
    main()
