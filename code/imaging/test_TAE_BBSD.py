"""Detector 3 鈥?TAE + BBSD (image + output), following the reference paper.

Both blocks are standardised on the control reference and concatenated, then the
same MMD machinery runs on the joint vector:

    z = [ (TAE - mu_tae)/sd_tae , (p - mu_p)/sd_p ]

Two variants are produced because the blocks have very different widths:
  * ``joint``        plain concatenation (256 + 14 dims), as described in the paper
  * ``joint_balanced`` each block divided by sqrt(dim) so the two blocks contribute
                      equally to squared distance
The balanced variant is reported alongside so the imbalance is visible rather
than hidden.

Run:  python test_TAE_BBSD.py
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


def zscore(ref: np.ndarray, *blocks: np.ndarray):
    mu = ref.mean(0)
    sd = ref.std(0) + 1e-8
    return [((b - mu) / sd).astype(np.float32) for b in blocks]


def main() -> None:
    ctl_t, st_t, g7_t, g9_t = V["t_control"], V["t_test_syn"], V["t_test_gamma070"], V["t_test_gamma090"]
    ctl_p, st_p, g7_p, g9_p = V["p_control"], V["p_test_syn"], V["p_test_gamma070"], V["p_test_gamma090"]

    tz = zscore(ctl_t, ctl_t, st_t, g7_t, g9_t)
    pz = zscore(ctl_p, ctl_p, st_p, g7_p, g9_p)

    def joint(a, b):
        return np.concatenate([a, b], axis=1)

    def balanced(a, b):
        return np.concatenate([a / np.sqrt(a.shape[1]), b / np.sqrt(b.shape[1])], axis=1)

    for tag, fn in (("joint", joint), ("joint_balanced", balanced)):
        ctl = fn(tz[0], pz[0])
        st = fn(tz[1], pz[1])
        g7 = fn(tz[2], pz[2])
        g9 = fn(tz[3], pz[3])
        for level, gam in (("gamma070", g7), ("gamma090", g9)):
            drift_lib.run_feature_space(
                name=f"TAE+BBSD {tag} ({level})",
                F_control=ctl, F_test=st, F_gamma=gam,
                fname=f"{PREFIX}JOINT_{tag}_{level}",
            )


if __name__ == "__main__":
    main()
