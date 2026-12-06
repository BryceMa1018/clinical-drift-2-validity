"""Update every number that changed when the CUSUM limit moved from 200 to 5000 streams."""

from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")

REPL = [
    # abstract
    ("the input channel detects a mild acquisition shift in 83% of 100 replications\n"
     "against 48% for the output channel (p = 2.8e-7), while the output channel detects\na label-prior\n"
     "shift in 100% against 72% (p = 8.3e-10). Calibrating on a same-source shadow period\n"
     "keeps the false-alarm rate at 2-3%;",
     "the input channel detects a mild acquisition shift in 80% of 100 replications\n"
     "against 48% for the output channel (p = 3.8e-6), while the output channel detects\n"
     "a label-prior shift in 100% against 68% (p = 2.4e-11). Calibrating on a same-source\n"
     "shadow period keeps the false-alarm rate at 1-3%;"),
    # 4.2 sequential acquisition
    ("Under sequential\nmonitoring the gap widens to **83% vs 48%** (p = 2.8e-7)",
     "Under sequential\nmonitoring the gap widens to **80% vs 48%** (p = 3.8e-6)"),
    # 4.2 label
    ("the output channel alarms in **100%** of\nreplications and the input channel in **72%** (p = 8.3e-10)",
     "the output channel alarms in **100%** of\nreplications and the input channel in **68%** (p = 2.4e-11)"),
    # 4.2 FPR
    ("False-alarm rates on a drift-free stream are **2%**, **3%** and **2%** for the\ninput, output and fused detectors respectively (100 replications; Wilson intervals\n0.2-8.5%)",
     "False-alarm rates on a drift-free stream are **1%**, **3%** and **1%** for the\ninput, output and fused detectors respectively (100 replications; Wilson intervals\n0.0-8.5%)"),
    # 4.2 cross-reference to the dose run
    ("reports 87% and 50% at the same\ngamma", "reports 83% and 50% at the same\ngamma"),
    # 4.3
    ("and 0.922\nversus 0.900 on the alarm metric", "and 0.920\nversus 0.900 on the alarm metric"),
    ("it is significant only inside the transition, at gamma = 0.91 (22/30 vs\n11/30, p = 0.009) and 0.90 (26/30 vs 15/30, p = 0.005), and marginal at 0.92\n(p = 0.064)",
     "it is significant only inside the transition, at gamma = 0.92 (15/30 vs\n6/30, p = 0.029), 0.91 (23/30 vs 11/30, p = 0.004) and 0.90 (25/30 vs 15/30,\np = 0.013)"),
    # 4.6 label dose
    ("the output channel rises monotonically\nfrom 3% to 97%, and the input channel stays below 7% until prevalence 0.15 and\nreaches only 67% at 0.25.",
     "the output channel rises monotonically\nfrom 0% to 97%, and the input channel stays below 4% until prevalence 0.15 and\nreaches only 67% at 0.25."),
]

text = io.open(SRC, encoding="utf-8").read()
missed = []
for old, new in REPL:
    if old in text:
        text = text.replace(old, new, 1)
        print("ok   ", old.splitlines()[0][:70])
    else:
        missed.append(old)
        print("MISS ", old.splitlines()[0][:70])

io.open(SRC, "w", encoding="utf-8").write(text)
print("\n%d replaced, %d missed" % (len(REPL) - len(missed), len(missed)))
for m in missed:
    print("---- still present? ----")
    print(m[:200])
