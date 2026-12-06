"""Step 1 — decode all images once into 160x160 uint8 caches.

Training on CPU is dominated by PNG decoding + resizing, not by the convolutions.
Decoding 23k images once (parallel) makes every later step fast.

Caches written to ``cache/``:
    train.npy        8000 x 160 x 160   (train split)
    control.npy      3000 x 160 x 160   (control split)
    test_syn.npy     3000 x 160 x 160   (test split, no drift)
    test_ap.npy      3000 x 160 x 160   (real AP portable images)
    test_gamma070.npy / test_gamma090.npy  (same test patients, gamma applied in memory)

plus ``names_<split>.csv`` giving the row order.

Run:  python 01_build_cache.py [--size 160] [--workers 12]
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

ROOT = r"D:\image_data_mjb"
SPLIT_DIR = os.path.join(ROOT, "analysis", "nih_split")
DATA_DIR = os.path.join(ROOT, "analysis", "nih_data")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

# split -> image folder
SPLITS = {
    "train": "train",
    "control": "control",
    "test_syn": "test_syn",
    "test_ap": "test_ap",
}
GAMMAS = {"test_gamma070": 0.70, "test_gamma090": 0.90}


def load_rows() -> dict[str, pd.DataFrame]:
    out = {}
    for split in SPLITS:
        df = pd.read_csv(os.path.join(SPLIT_DIR, f"{split}.csv"))
        out[split] = df.sort_values("patient_id").reset_index(drop=True)
    return out


def _decode(path: str, size: int) -> np.ndarray:
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _chunk(job):
    folder, names, size, gamma = job
    arr = np.empty((len(names), size, size), dtype=np.uint8)
    lut = None
    if gamma is not None:
        x = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip((x ** gamma) * 255.0, 0, 255).astype(np.uint8)
    for i, name in enumerate(names):
        a = _decode(os.path.join(DATA_DIR, folder, name), size)
        arr[i] = a if lut is None else lut[a]
    return arr


def build(folder: str, names: list[str], size: int, gamma, workers: int, label: str) -> np.ndarray:
    n = len(names)
    idx = np.linspace(0, n, workers + 1).astype(int)
    jobs = [(folder, names[idx[i]:idx[i + 1]], size, gamma) for i in range(workers)
            if idx[i + 1] > idx[i]]
    t0 = time.time()
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, part in enumerate(ex.map(_chunk, jobs), 1):
            parts.append(part)
    arr = np.concatenate(parts)
    print(f"  {label:18s} {arr.shape}  {time.time() - t0:5.0f}s", flush=True)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    rows = load_rows()
    t0 = time.time()
    for split, folder in SPLITS.items():
        out = os.path.join(CACHE, f"{split}.npy")
        names = rows[split]["image"].tolist()
        rows[split].to_csv(os.path.join(CACHE, f"names_{split}.csv"), index=False)
        if os.path.exists(out):
            print(f"  {split:18s} cached")
            continue
        arr = build(folder, names, args.size, None, args.workers, split)
        np.save(out, arr)

    for name, gamma in GAMMAS.items():
        out = os.path.join(CACHE, f"{name}.npy")
        if os.path.exists(out):
            print(f"  {name:18s} cached")
            continue
        arr = build("test_syn", rows["test_syn"]["image"].tolist(), args.size,
                    gamma, args.workers, name)
        np.save(out, arr)

    print("done in %.0f s" % (time.time() - t0))
    for f in sorted(os.listdir(CACHE)):
        if f.endswith(".npy"):
            print("  %-22s %6.0f MB" % (f, os.path.getsize(os.path.join(CACHE, f)) / 2**20))


if __name__ == "__main__":
    main()
