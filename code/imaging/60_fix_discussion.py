"""Update the discussion's cross-references to the re-run numbers."""

from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")

PAIRS = [
    ("are not\ninterchangeable, and the difference is not marginal: 83% vs 48% and 100% vs 72% in the two drift families.",
     "are not\ninterchangeable, and the difference is not marginal: 80% vs 48% and 100% vs 68% in the two drift families."),
    ("The same statistic with the same data produced a 2% or a 20% false-alarm rate",
     "The same statistic with the same data produced a 1% or a 20% false-alarm rate"),
]

text = io.open(SRC, encoding="utf-8").read()
for old, new in PAIRS:
    if old in text:
        text = text.replace(old, new, 1)
        print("ok   ", old[:60])
    else:
        print("MISS ", old[:60])
io.open(SRC, "w", encoding="utf-8").write(text)

# report any remaining stale numbers
import re
for pat in ["83%", "72%", "2.8e-7", "8.3e-10", "97% and 73%"]:
    hits = [m.start() for m in re.finditer(re.escape(pat), text)]
    if hits:
        print("still present: %s (%d)" % (pat, len(hits)))
