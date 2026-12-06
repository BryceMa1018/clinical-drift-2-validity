"""Extract the split images from the raw zips, write drift variants, cache features.

Output layout
-------------
analysis/nih_data/<split>/<image>.png             train, control, test_ap, test_syn (base)
analysis/nih_data/test_syn_<variant>/<image>.png  drifted copies of the test_syn base set
analysis/nih_data/features.npz                    cheap features for the MMD checks

Parallel over chunks of images; every chunk is one task in a process pool.

Run:  python 02_materialize.py [--workers 10]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_ops import DRIFTS  # noqa: E402

RAW = r"D:\image_data_mjb\raw"
SPLIT_DIR = r"D:\image_data_mjb\analysis\nih_split"
OUT = r"D:\image_data_mjb\analysis\nih_data"
POOL = 32
CHUNK = 120


def features(im: Image.Image) -> np.ndarray:
    a = np.asarray(im, dtype=np.float32) / 255.0
    p = a.reshape(POOL, 1024 // POOL, POOL, 1024 // POOL).mean(axis=(1, 3)).ravel()
    h = np.histogram(a, bins=32, range=(0.0, 1.0))[0].astype(np.float32)
    h /= h.sum()
    return np.concatenate([p, h]).astype(np.float32)


def run_chunk(task):
    """task = (zip_name, [(image, split), ...], out_root)"""
    zname, rows, out_root = task
    names, splits, variants, feats = [], [], [], []
    sizes = set()
    os.makedirs(out_root, exist_ok=True)
    with zipfile.ZipFile(os.path.join(RAW, zname)) as zf:
        members = {os.path.basename(n): n for n in zf.namelist() if not n.endswith("/")}
        for image, split in rows:
            with zf.open(members[image]) as fh:
                im = Image.open(fh)
                im.load()
            im = im.convert("L")
            if im.size != (1024, 1024):
                sizes.add(im.size)
                im = im.resize((1024, 1024), Image.BICUBIC)
            base_dir = os.path.join(out_root, split)
            os.makedirs(base_dir, exist_ok=True)
            im.save(os.path.join(base_dir, image), format="PNG")
            names.append(image)
            splits.append(split)
            variants.append("base")
            feats.append(features(im))
            if split == "test_syn":
                for vname, fn in DRIFTS.items():
                    div = fn(im)
                    vdir = os.path.join(out_root, f"test_syn_{vname}")
                    os.makedirs(vdir, exist_ok=True)
                    div.save(os.path.join(vdir, image), format="PNG")
                    names.append(image)
                    splits.append(split)
                    variants.append(vname)
                    feats.append(features(div))
    return names, splits, variants, feats, list(sizes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    man = pd.read_csv(os.path.join(SPLIT_DIR, "manifest.csv"))
    tasks = []
    for zname, sub in man.groupby("zip"):
        rows = list(zip(sub["image"], sub["split"]))
        for i in range(0, len(rows), CHUNK):
            tasks.append((zname, rows[i:i + CHUNK], OUT))
    print(f"{len(man)} images, {len(tasks)} chunks, {args.workers} workers", flush=True)

    t0 = time.time()
    names, splits, variants, feats, sizes = [], [], [], [], set()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, s, v, f, sz in ex.map(run_chunk, tasks):
            names += n
            splits += s
            variants += v
            feats += f
            sizes |= set(sz)
            done += len(n)
            if done % 1200 < CHUNK:
                print(f"  {done} images, {time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(
        os.path.join(OUT, "features.npz"),
        names=np.array(names),
        split=np.array(splits),
        variant=np.array(variants),
        feats=np.stack(feats),
    )
    print("non-1024 sizes resized:", sizes)
    print("rows:", len(names), "| %.1f min" % ((time.time() - t0) / 60))
    print("wrote", os.path.join(OUT, "features.npz"))


if __name__ == "__main__":
    main()
