"""Detector 1 鈥?TAE (image representation).

MMD on the 256-d autoencoder latent code:
  * discrete permutation test, control vs test
  * sequential CUSUM-SPC over 10 windows, drift injected from window 6

Run:  python test_TAE.py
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
    control = V["t_control"]
    test = V["t_test_syn"]
    for level in ("gamma070", "gamma090"):
        drift_lib.run_feature_space(
            name=f"TAE ({level})",
            F_control=control,
            F_test=test,
            F_gamma=V[f"t_test_{level}"],
            fname=f"{PREFIX}TAE_{level}",
        )


if __name__ == "__main__":
    main()
