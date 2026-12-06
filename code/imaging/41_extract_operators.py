"""Non-intensity operators — do the other degradations hurt the model?

The gamma ladder is a global intensity change and the probe absorbs it completely,
which makes "drift distance does not rank harm" vulnerable to the objection that
gamma is simply a benign operator. This extracts features under four further
degradations that are plausible in a real deployment, using exactly the same
loading and preprocessing as the gamma sets:

    blur   Gaussian blur, radius 1.5        (motion / degraded optics)
    noise  additive Gaussian, sigma 0.05    (low-dose / detector noise)
    jpeg   JPEG round-trip, quality 30      (PACS transcoding)
    down   downsample to 112 then back      (display / storage pipeline)

Run:  python 41_extract_operators.py [--size 224] [--batch 32]
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import io
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
DATA = os.path.join(ROOT, "analysis", "nih_data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagenet_features")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OPS = ["blur", "noise", "jpeg", "down"]


def apply_op(arr: np.ndarray, op: str, rng: np.random.Generator, size: int) -> np.ndarray:
    """arr: uint8 HxW. Returns uint8 HxW."""
    if op == "blur":
        im = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=1.5))
        return np.asarray(im)
    if op == "noise":
        a = arr.astype(np.float32) / 255.0
        a = a + rng.normal(0.0, 0.05, a.shape)
        return np.clip(a * 255.0, 0, 255).astype(np.uint8)
    if op == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=30)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("L"))
    if op == "down":
        im = Image.fromarray(arr)
        small = im.resize((size // 2, size // 2), Image.BILINEAR)
        return np.asarray(small.resize((size, size), Image.BILINEAR))
    raise ValueError(op)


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

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    t_all = time.time()
    for op in OPS:
        path = os.path.join(OUT, f"test_op_{op}.npy")
        if os.path.exists(path):
            print("  %-8s cached" % op, flush=True)
            continue
        rng = np.random.default_rng(4242)          # same noise realisation per row if re-run
        feats = np.zeros((len(df), 512), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for start in range(0, len(df), args.batch):
                stop = min(start + args.batch, len(df))
                batch = np.zeros((stop - start, 3, args.size, args.size), dtype=np.float32)
                for k, i in enumerate(range(start, stop)):
                    im = Image.open(os.path.join(DATA, "test_syn", df.loc[i, "image"])).convert("L")
                    im = im.resize((args.size, args.size), Image.BILINEAR)
                    a = apply_op(np.asarray(im), op, rng, args.size).astype(np.float32) / 255.0
                    batch[k] = np.stack([a, a, a])
                xb = (torch.from_numpy(batch) - MEAN) / STD
                feats[start:stop] = net(xb).numpy()
        np.save(path, feats)
        print("  %-8s %5d  %s  %.0fs" % (op, len(df), feats.shape, time.time() - t0), flush=True)

    print("done in %.0fs" % (time.time() - t_all))


if __name__ == "__main__":
    main()
