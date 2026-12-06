"""Update the two-arm sensitivity numbers to the n_boot=5000 rerun of both arms."""

from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")

PAIRS = [
    # section 4.2, contaminated-arm comparison
    ("The complementarity reproduces in the contaminated arm (input 96% vs output 51% on\n"
     "mild acquisition; output 100% vs input 17% on label shift), so the direction is not\n"
     "an artefact of pretraining. The magnitude is not: the input channel's label-shift\n"
     "sensitivity moves from 17% to 72% when the backbone is swapped.",
     "The complementarity reproduces in the contaminated arm (input 97% vs output 45% on\n"
     "mild acquisition; output 100% vs input 14% on label shift), so the direction is not\n"
     "an artefact of pretraining. The magnitude is not: the input channel's label-shift\n"
     "sensitivity moves from 14% to 68% when the backbone is swapped."),
    # discussion
    ("channels are not interchangeable, and the difference is not marginal: 83% vs 48% and\n"
     "100% vs 72% in the two drift families.",
     "channels are not interchangeable, and the difference is not marginal: 80% vs 48% and\n"
     "100% vs 68% in the two drift families."),
    ("the input channel's label-shift sensitivity from 72% to 17% without changing\n"
     "anything else.",
     "the input channel's label-shift sensitivity from 68% to 14% without changing\n"
     "anything else."),
    ("The same statistic with the same data produced a 2% or a 20% false-alarm rate",
     "The same statistic with the same data produced a 1% or a 20% false-alarm rate"),
]

text = io.open(SRC, encoding="utf-8").read()
for old, new in PAIRS:
    if old in text:
        text = text.replace(old, new, 1)
        print("ok   ", old.splitlines()[0][:70])
    else:
        print("MISS ", old.splitlines()[0][:70])
io.open(SRC, "w", encoding="utf-8").write(text)
