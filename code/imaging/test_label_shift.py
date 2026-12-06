"""Phase 2 — the reverse complementarity case: label-prior drift.

Windows 6-10 are enriched for Effusion (4.4% -> 25%) by *resampling patients*.
No pixel changes at all: every image is one of the same 3,000 test images, in
its original form. Only the mixture P(Y) moves, and with it the marginal P(X).

Expectation
    BBSD (output) : large shift  -> must fire
    TAE  (image)  : the marginal mixture moves, but the two conditional clouds
                    overlap, so the 512-d MMD should be weak -> should *not* fire

If that holds, together with the gamma result (TAE fires, BBSD does not) we have
both directions of the complementarity argument.

Run:  python test_label_shift.py [vectors.npz] [prefix]
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

import drift_lib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")

V_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "outputs", "vectors_xrv.npz")
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "ls_"
V = np.load(V_PATH, allow_pickle=True)

BASE_PREV = 0.0443          # natural Effusion prevalence in test_syn
TARGET_PREV = 0.25          # enriched prevalence in windows 6-10
SEED = 3


def window_indices(pos: np.ndarray, neg: np.ndarray, prev: float,
                   rng: np.random.Generator, n: int = drift_lib.WINDOW) -> np.ndarray:
    k = int(round(prev * n))
    p = rng.choice(pos, k, replace=False)
    q = rng.choice(neg, n - k, replace=False)
    return np.concatenate([p, q])


def main() -> None:
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    print("pool: %d rows, %d Effusion-positive (%.1f%%); windows of %d, target %.0f%% from window 6"
          % (len(df), len(pos), 100 * y.mean(), drift_lib.WINDOW, 100 * TARGET_PREV))

    rng = np.random.default_rng(SEED)
    windows = []
    for w in range(drift_lib.N_WINDOWS):
        prev = BASE_PREV if w < drift_lib.ONSET else TARGET_PREV
        windows.append(window_indices(pos, neg, prev, rng))
    null_windows = [window_indices(pos, neg, BASE_PREV, rng) for _ in range(drift_lib.N_WINDOWS)]

    # verify the enrichment actually happened
    obs = [float(y[w].mean()) for w in windows]
    print("window prevalence:", " ".join("%.2f" % p for p in obs))

    sets = {
        "TAE": (V["t_control"], V["t_test_syn"]),
        "BBSD": (V["p_control"], V["p_test_syn"]),
    }
    zt = lambda a, ref: (a - ref.mean(0)) / (ref.std(0) + 1e-8)
    ctl_t, all_t = V["t_control"], V["t_test_syn"]
    ctl_p, all_p = V["p_control"], V["p_test_syn"]
    sets["JOINT_joint"] = (np.concatenate([zt(ctl_t, ctl_t), zt(ctl_p, ctl_p)], axis=1),
                           np.concatenate([zt(all_t, ctl_t), zt(all_p, ctl_p)], axis=1))
    # block-balanced variant: each block / sqrt(dim) so the 512-d block cannot
    # drown the 14-d one
    def bal(a):
        return a / np.sqrt(a.shape[1])
    sets["JOINT_balanced"] = (bal(sets["JOINT_joint"][0]), bal(sets["JOINT_joint"][1]))

    for name, (F_control, F_pool) in sets.items():
        drift_lib.run_index_stream(name, F_control, F_pool, windows, null_windows,
                                   fname=f"{PREFIX}{name}")


if __name__ == "__main__":
    main()
