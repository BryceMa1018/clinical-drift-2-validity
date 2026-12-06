"""Phase 0.2 — extract pretrained features for every set.

Backbone : TorchXRayVision DenseNet-121 (``densenet121-res224-nih``)  -> 1024-d
TAE      : TorchXRayVision ResNetAE   (``101-elastic``)              -> 512-d
           this is the *same kind of object* the reference paper uses for TAE:
           an unsupervised autoencoder, independent of the classifier.

Both are frozen; no training happens here. Checkpointed per set, so an
interrupted run resumes where it stopped.

Run:  python 06_extract_xrv_features.py [--batch 32]
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
DATA = os.path.join(ROOT, "analysis", "nih_data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xrv_features")
SIZE = 224


def sets():
    """(name, image folder, gamma, need_cls, need_tae).

    TAE is only needed where the detector looks at image representation, and the
    ResNetAE is ~3x the cost of DenseNet, so train (8000 images, classifier only)
    and test_ap (not used) skip it.
    """
    return [
        ("train", "train", None, True, False),
        ("control", "control", None, True, True),
        ("test_syn", "test_syn", None, True, True),
        ("test_gamma070", "test_syn", 0.70, True, True),
        ("test_gamma080", "test_syn", 0.80, True, True),
        ("test_gamma085", "test_syn", 0.85, True, True),
        ("test_gamma090", "test_syn", 0.90, True, True),
        ("test_gamma095", "test_syn", 0.95, True, True),
    ]


def rows_for(name: str) -> pd.DataFrame:
    base = "test_syn" if name.startswith("test_gamma") else name
    return pd.read_csv(os.path.join(SPLIT, f"{base}.csv")).sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    import torch
    import torchxrayvision as xrv

    torch.set_num_threads(16)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    d = xrv.models.DenseNet(weights="densenet121-res224-nih")
    d.eval()
    ae = xrv.autoencoders.ResNetAE(weights="101-elastic")
    ae.eval()
    print("models loaded in %.0fs" % (time.time() - t0), flush=True)

    for name, folder, gamma, need_cls, need_tae in sets():
        f_cls = os.path.join(OUT, f"{name}_cls.npy")
        f_tae = os.path.join(OUT, f"{name}_tae.npy")
        have = (not need_cls or os.path.exists(f_cls)) and (not need_tae or os.path.exists(f_tae))
        if have:
            print("  %-14s cached" % name, flush=True)
            continue
        df = rows_for(name)
        lut = None
        if gamma is not None:
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip((x ** gamma) * 255.0, 0, 255).astype(np.uint8)

        cls_feats = np.zeros((len(df), 1024), dtype=np.float32) if need_cls else None
        tae_feats = np.zeros((len(df), 512), dtype=np.float32) if need_tae else None
        t1 = time.time()
        with torch.no_grad():
            for start in range(0, len(df), args.batch):
                stop = min(start + args.batch, len(df))
                batch = np.zeros((stop - start, 1, SIZE, SIZE), dtype=np.float32)
                for k, i in enumerate(range(start, stop)):
                    im = Image.open(os.path.join(DATA, folder, df.loc[i, "image"])).convert("L")
                    im = im.resize((SIZE, SIZE), Image.BILINEAR)
                    a = np.asarray(im, dtype=np.uint8)
                    if lut is not None:
                        a = lut[a]
                    batch[k, 0] = xrv.datasets.normalize(a.astype(np.float32), 255)
                xb = torch.from_numpy(batch)
                if need_cls:
                    cls_feats[start:stop] = d.features(xb).mean((2, 3)).numpy()
                if need_tae:
                    tae_feats[start:stop] = ae.encode(xb).mean((2, 3)).numpy()
        if need_cls:
            np.save(f_cls, cls_feats)
        if need_tae:
            np.save(f_tae, tae_feats)
        print("  %-14s %5d  cls %s tae %s  %.0fs"
              % (name, len(df),
                 "-" if cls_feats is None else cls_feats.shape,
                 "-" if tae_feats is None else tae_feats.shape,
                 time.time() - t1), flush=True)

    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
