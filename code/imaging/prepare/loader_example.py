"""Minimal torch-free reader for the NIH drift splits.

    from loader_example import NIHSplit, LABELS
    ds = NIHSplit(r"D:\\image_data_mjb\\analysis\\nih_data", "train")
    img, y, meta = ds[0]          # img: PIL "L" 1024x1024, y: float32[14], meta: dict

Drop-in for a PyTorch Dataset: return np.asarray(img) or a transform(img) instead.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]
# splits whose images live in analysis/nih_data/<name>/
SPLITS = ["train", "control", "test_syn", "test_ap"] + [
    f"test_syn_{v}" for v in ["res512", "jpeg50", "gamma070", "noise005", "combo_mild"]
]


class NIHSplit:
    def __init__(self, root: str, split: str, split_dir: str | None = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.root = root
        self.split = split
        self.dir = os.path.join(root, split)
        base = split.replace("test_syn_", "test_syn")
        csv = os.path.join(split_dir or r"D:\image_data_mjb\analysis\nih_split", f"{base}.csv")
        self.meta = pd.read_csv(csv)
        self.labels = np.array(
            [[l in s.split("|") for l in LABELS] for s in self.meta["labels"]], dtype=np.float32
        )

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, i: int):
        row = self.meta.iloc[i]
        img = Image.open(os.path.join(self.dir, row["image"])).convert("L")
        return img, self.labels[i].copy(), row.to_dict()

    def describe(self) -> str:
        prev = self.labels.mean(0)
        return (f"{self.split}: n={len(self)} | No Finding={np.mean(self.labels.sum(1) == 0):.3f} | "
                + ", ".join(f"{l}={p:.3f}" for l, p in zip(LABELS, prev) if p > 0.01))


if __name__ == "__main__":
    root = r"D:\image_data_mjb\analysis\nih_data"
    for s in SPLITS:
        if os.path.isdir(os.path.join(root, s)):
            print(NIHSplit(root, s).describe())
