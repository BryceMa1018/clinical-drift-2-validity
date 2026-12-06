"""Apply the final structural edit to the manuscript.

1. Move the "what label-prior shift actually harms" section from 4.6 to 4.3, so the
   one case where detection and harm are *not* decoupled appears early.
2. Point the figure inventory at figures/final/.
"""

from __future__ import annotations

import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")

text = io.open(SRC, encoding="utf-8").read()

start = text.index("### 4.6 What label-prior shift actually harms")
end = text.index("### 4.7 How much monitoring data is needed")
block = text[start:end]
text = text[:start] + text[end:]

block = block.replace("### 4.6 What label-prior shift actually harms",
                      "### 4.3 What label-prior shift actually harms")

# renumber the sections that follow the new 4.3
for old, new in (("4.3 The advantage", "4.4 The advantage"),
                 ("4.4 Natural drift", "4.5 Natural drift"),
                 ("4.5 Label-prior drift", "4.6 Label-prior drift")):
    text = text.replace("### " + old, "### " + new)

anchor = "### 4.4 The advantage is confined to the transition region"
text = text.replace(anchor, block + anchor, 1)

text = text.replace("| `figures/fig1_detection_rates.png`", "| `figures/final/fig1_detection_rates.png`")
text = text.replace("| `figures/fig2_dose_response.png`", "| `figures/final/fig2_dose_response.png`")
text = text.replace("| `figures/fig3_temporal_drift.png`", "| `figures/final/fig3_temporal.png`")
text = text.replace("| `figures/fig4_label_dose.png`", "| `figures/final/fig4_label_dose.png`")
text = text.replace("| `figures/fig5_sample_size.png`", "| `figures/final/fig5_sample_size.png`")
text = text.replace("| `figures/fig6_chexpert.png`", "| `figures/final/fig6_chexpert.png`")
text = text.replace("| `figures/fig7_harm.png`", "| `figures/final/fig7_harm.png`")

io.open(SRC, "w", encoding="utf-8").write(text)

heads = re.findall(r"^### (4\.\d+) ([^\n]+)$", text, flags=re.M)
print("resulting subsection order:")
for num, title in heads:
    print("  %s  %s" % (num, title[:60]))
