"""Does k = 0.5 impose a detection floor we are partly measuring?

CUSUM increments are (z - k). If a drift moves the window statistic by less than k
standard deviations, every increment is negative, the statistic returns to zero, and
no amount of monitoring can ever produce an alarm. With k fixed at 0.5 the detector
therefore has a hard floor at half a sigma per window, independent of horizon.

This prints the mean per-window z under each drift family, so we can see which of our
results sit on that floor — in particular the input channel's poor performance on
label-prior drift.

Run:  python 56_k_floor.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")
FEAT = os.path.join(HERE, "imagenet_features")

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
ONSET = 5


def main() -> None:
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y = df["labels"].str.contains("Effusion", regex=False).to_numpy().astype(int)

    rows = []
    for method in ("TAE", "BBSD"):
        pre = "t" if method == "TAE" else "p"
        if method == "TAE":
            ctl = V["t_control"]
            base = V["t_test_syn"]
            g90 = V["t_test_gamma090"]
        else:
            ctl = V["p_control"]
            base = V["p_test_syn"]
            g90 = V["p_test_gamma090"]

        rng = np.random.default_rng(11000)
        ref = ctl[rng.permutation(len(ctl))][:N_REF]
        p0 = rng.permutation(len(base))
        b, g = base[p0], g90[p0]
        shadow = b[:SHADOW]
        mon = np.arange(SHADOW, len(b))

        m_sh = L.MMD(ref, shadow)
        rng_s = np.random.default_rng(11001)
        draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False)) for _ in range(200)])
        mu, sd = float(draws.mean()), float(draws.std(ddof=1))

        m_b = L.MMD(ref, b, gamma=m_sh.gamma)
        m_g = L.MMD(ref, g, gamma=m_sh.gamma)
        mrows = mon[rng.permutation(len(mon))]
        wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

        # acquisition drift: windows 6-10 use gamma 0.90
        st_acq = np.concatenate([m_b.stats_many(wins[:ONSET]), m_g.stats_many(wins[ONSET:])])
        z_acq = (st_acq[ONSET:] - mu) / sd

        rows.append({"method": method, "family": "acquisition gamma 0.90",
                     "mean_z": float(np.mean(z_acq)), "max_z": float(np.max(z_acq))})

        # label-prior drift: windows 6-10 resampled to a higher prevalence
        ym = y[p0][mon]
        pos, neg = np.where(ym == 1)[0], np.where(ym == 0)[0]
        for prev in (0.10, 0.25):
            rng_l = np.random.default_rng(int(11000 + prev * 1000))
            idx = []
            for i in range(N_WIN):
                pp = 0.0443 if i < ONSET else prev
                k = int(round(pp * WIN))
                idx.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                           rng_l.choice(neg, WIN - k, replace=False)]))
            st = m_b.stats_many([mon[x] for x in idx])
            z = (st[ONSET:] - mu) / sd
            rows.append({"method": method, "family": "label prior %.2f" % prev,
                         "mean_z": float(np.mean(z)), "max_z": float(np.max(z))})
        print("  %s done" % method, flush=True)

    print("\n%-6s %-24s %8s %8s" % ("chan", "family", "mean z", "max z"))
    for r in rows:
        print("%-6s %-24s %8.2f %8.2f" % (r["method"], r["family"], r["mean_z"], r["max_z"]))
    print("\nk = %.1f  ->  increments (z - k) are negative whenever mean z < k" % L.K)

    with open(os.path.join(OUT, "k_floor.json"), "w", encoding="utf-8") as fh:
        json.dump({"k": L.K, "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
