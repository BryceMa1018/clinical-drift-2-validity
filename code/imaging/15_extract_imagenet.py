"""Leakage-free arm — ImageNet ResNet-18 features for every set.

The previous arm used TorchXRayVision weights trained *on NIH*, so our control and
test patients were almost certainly in their pretraining set. ResNet-18 trained on
ImageNet has never seen a chest X-ray, so any conclusion drawn from this arm cannot
be an artefact of pretraining contamination.

TAE here is the same embedding (512-d): a fixed image representation, independent
of the labels. BBSD is a logistic probe on top of it, fitted on the train split.

Run:  python 15_extract_imagenet.py [--size 224]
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

ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
DATA = os.path.join(ROOT, "analysis", "nih_data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagenet_features")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

SETS = [
    ("train", "train", None),
    ("control", "control", None),
    ("test_syn", "test_syn", None),
    ("test_gamma070", "test_syn", 0.70),
    ("test_gamma080", "test_syn", 0.80),
    ("test_gamma085", "test_syn", 0.85),
    ("test_gamma090", "test_syn", 0.90),
    ("test_gamma095", "test_syn", 0.95),
    ("test_gamma094", "test_syn", 0.94),
    ("test_gamma093", "test_syn", 0.93),
    ("test_gamma092", "test_syn", 0.92),
    ("test_gamma091", "test_syn", 0.91),
]


def rows_for(name: str) -> pd.DataFrame:
    base = "test_syn" if name.startswith("test_gamma") else name
    return pd.read_csv(os.path.join(SPLIT, f"{base}.csv")).sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(16)
    os.makedirs(OUT, exist_ok=True)
    import torchvision.models as M
    net = M.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net.eval()
    print("resnet18 ready", flush=True)

    t_all = time.time()
    for name, folder, gamma in SETS:
        path = os.path.join(OUT, f"{name}.npy")
        if os.path.exists(path):
            print("  %-14s cached" % name, flush=True)
            continue
        df = rows_for(name)
        lut = None
        if gamma is not None:
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip((x ** gamma) * 255.0, 0, 255).astype(np.uint8)
        feats = np.zeros((len(df), 512), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for start in range(0, len(df), args.batch):
                stop = min(start + args.batch, len(df))
                batch = np.zeros((stop - start, 3, args.size, args.size), dtype=np.float32)
                for k, i in enumerate(range(start, stop)):
                    im = Image.open(os.path.join(DATA, folder, df.loc[i, "image"])).convert("L")
                    im = im.resize((args.size, args.size), Image.BILINEAR)
                    a = np.asarray(im, dtype=np.float32) / 255.0
                    if lut is not None:
                        a = lut[(a * 255).astype(np.uint8)].astype(np.float32) / 255.0
                    batch[k] = np.stack([a, a, a])
                xb = (torch.from_numpy(batch) - MEAN) / STD
                feats[start:stop] = net(xb).numpy()
        np.save(path, feats)
        print("  %-14s %5d  %s  %.0fs" % (name, len(df), feats.shape, time.time() - t0), flush=True)

    print("done in %.0fs" % (time.time() - t_all))


if __name__ == "__main__":
    main()
