"""Extreme gamma levels, to locate where the operator actually starts to hurt.

The paper's ladder stops at gamma = 0.70 and is harmless throughout, which invites
the objection that we simply never pushed hard enough. This extracts five further
levels — brightening to 0.40 and darkening to 1.80 — so the harm curve can be traced
from "no effect" to "clear effect" and the onset located on the MMD axis.

Same loading and preprocessing as 15_extract_imagenet.py.

Run:  python 53_extreme_gamma.py [--batch 32]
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

LEVELS = [("060", 0.60), ("050", 0.50), ("040", 0.40), ("140", 1.40), ("180", 1.80)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(16)
    import torchvision.models as M
    net = M.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net.eval()

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    t_all = time.time()
    for tag, g in LEVELS:
        path = os.path.join(OUT, f"test_gamma{tag}.npy")
        if os.path.exists(path):
            print("  gamma%s cached" % tag, flush=True)
            continue
        x = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip((x ** g) * 255.0, 0, 255).astype(np.uint8)
        feats = np.zeros((len(df), 512), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for start in range(0, len(df), args.batch):
                stop = min(start + args.batch, len(df))
                batch = np.zeros((stop - start, 3, args.size, args.size), dtype=np.float32)
                for k, i in enumerate(range(start, stop)):
                    im = Image.open(os.path.join(DATA, "test_syn", df.loc[i, "image"])).convert("L")
                    im = im.resize((args.size, args.size), Image.BILINEAR)
                    a = lut[np.asarray(im, dtype=np.uint8)].astype(np.float32) / 255.0
                    batch[k] = np.stack([a, a, a])
                xb = (torch.from_numpy(batch) - MEAN) / STD
                feats[start:stop] = net(xb).numpy()
        np.save(path, feats)
        print("  gamma%-6s %5d  %s  %.0fs" % (tag, len(df), feats.shape, time.time() - t0), flush=True)

    print("done in %.0fs" % (time.time() - t_all))


if __name__ == "__main__":
    main()
