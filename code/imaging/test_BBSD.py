"""Detector 2 鈥?BBSD (model output).

MMD on the 14-dim predicted probabilities, i.e. black-box: only the model's
outputs are needed, never the images.

Run:  python test_BBSD.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

import drift_lib

HERE = os.path.dirname(os.path.abspath(__file__))
V_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "outputs", "vectors.npz")
PREFIX = sys.argv[2] if len(sys.argv) > 2 else ""
V = np.load(V_PATH)


def main() -> None:
    control = V["p_control"]
    test = V["p_test_syn"]
    for level in ("gamma070", "gamma090"):
        drift_lib.run_feature_space(
            name=f"BBSD ({level})",
            F_control=control,
            F_test=test,
            F_gamma=V[f"p_test_{level}"],
            fname=f"{PREFIX}BBSD_{level}",
        )


if __name__ == "__main__":
    main()
