"""Update the sample-size and C2ST passages to the n_boot=5000 run."""

from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")

PAIRS = [
    ("shift; at 750 images, 80% and 37%; at 1,500 images, 97% and 73%. A deployment",
     "shift; at 750 images, 73% and 40%; at 1,500 images, 93% and 77%. A deployment"),
    ("97% on acquisition for the input channel, 70% vs 43% for the output channel), and",
     "93% on acquisition for the input channel, 67% vs 50% for the output channel), and"),
    ("rate rises from 3% to 10% as the window count doubles. At a fixed budget, fewer and",
     "rate rises from 3% to 7% as the window count doubles. At a fixed budget, fewer and"),
    ("calibration — cuts detection sharply: 13% vs 83% for the input channel on mild",
     "calibration — cuts detection sharply: 13% vs 80% for the input channel on mild"),
    ("acquisition drift and 7% vs 72% on label shift; the output channel drops from 48% to",
     "acquisition drift and 0% vs 68% on label shift; the output channel drops from 48% to"),
    ("27% and from 100% to 70%.", "27% and from 100% to 63%."),
]

text = io.open(SRC, encoding="utf-8").read()
for old, new in PAIRS:
    if old in text:
        text = text.replace(old, new, 1)
        print("ok   ", old[:60])
    else:
        print("MISS ", old[:60])
io.open(SRC, "w", encoding="utf-8").write(text)
