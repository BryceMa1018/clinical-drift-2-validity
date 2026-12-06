"""CheXpert feature extraction — same backbone, same preprocessing, same ladder.

Each CheXpert image is decoded once and pushed through ResNet-18 under the base
condition and under every gamma level, so the dose-response can be replicated at
the second site exactly as it was at the first.

Run:  python 33_chexpert_features.py [--batch 32]
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = r"D:\image_data_mjb\raw\chexpert\archive.zip"
CHX = os.path.join(HERE, "chexpert")
OUT = os.path.join(HERE, "imagenet_features")
SIZE = 224
LEVELS = [("1.00", None), ("0.95", 0.95), ("0.92", 0.92), ("0.91", 0.91),
          ("0.90", 0.90), ("0.85", 0.85), ("0.80", 0.80), ("0.70", 0.70)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(16)
    import torchvision.models as M
    net = M.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net.eval()

    man = pd.read_csv(os.path.join(CHX, "manifest.csv"))
    luts = {}
    for name, g in LEVELS:
        if g is None:
            luts[name] = None
        else:
            x = np.arange(256, dtype=np.float32) / 255.0
            luts[name] = np.clip((x ** g) * 255.0, 0, 255).astype(np.uint8)

    feats = {name: np.zeros((len(man), 512), dtype=np.float32) for name, _ in LEVELS}
    z = zipfile.ZipFile(ZIP)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(man), args.batch):
            stop = min(start + args.batch, len(man))
            raw = np.zeros((stop - start, SIZE, SIZE), dtype=np.uint8)
            for k, p in enumerate(man["zip_path"].iloc[start:stop]):
                with z.open(p) as fh:
                    im = Image.open(io.BytesIO(fh.read())).convert("L")
                raw[k] = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)
            for name, _ in LEVELS:
                a = raw if luts[name] is None else luts[name][raw]
                x = torch.from_numpy(a.astype(np.float32) / 255.0).unsqueeze(1)
                x = x.repeat(1, 3, 1, 1)
                x = (x - MEAN) / STD
                feats[name][start:stop] = net(x).numpy()
            if (start // args.batch) % 20 == 0:
                print("  %d/%d  %.0fs" % (stop, len(man), time.time() - t0), flush=True)

    for name, _ in LEVELS:
        np.save(os.path.join(OUT, f"chex_{name}.npy"), feats[name])
    with open(os.path.join(CHX, "feature_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"n": len(man), "size": SIZE, "levels": [n for n, _ in LEVELS],
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
