"""Diagnose why BBSD's sequential false-alarm rate is ~20% while TAE's is ~5%.

Two candidate causes:
  (a) split offset   - windows drawn from the test split have systematically higher
                       MMD^2 than windows drawn from the control split;
  (b) heavy tail     - the window statistic for the 14-d probability space has a
                       heavier right tail than the control-pool draw suggests,
                       so a mean/sd normalisation plus a bootstrap threshold that
                       resamples only 300 draws underestimates the CUSUM maximum.

Run:  python 17_diagnose_fpr.py [vectors.npz]
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys

import numpy as np

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
V_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "vectors_in.npz")


def blocks(V, method):
    if method == "TAE":
        return V["t_control"], V["t_test_syn"]
    return V["p_control"], V["p_test_syn"]


def main() -> None:
    V = np.load(V_PATH, allow_pickle=True)
    for method in ["TAE", "BBSD"]:
        ctl, test = blocks(V, method)
        rng = np.random.default_rng(0)
        pc = rng.permutation(len(ctl))
        Fc = ctl[pc]
        ref, pool_c = Fc[:L.N_REF], Fc[L.N_REF:]
        m_c = L.MMD(ref, pool_c)
        control_stats = np.array([m_c.stat(rng.choice(len(pool_c), L.WINDOW, replace=False))
                                  for _ in range(300)])

        test_stats = []
        for r in range(20):
            rp = np.random.default_rng(100 + r)
            perm = rp.permutation(len(test))
            m_t = L.MMD(ref, test[perm], gamma=m_c.gamma)
            test_stats.extend(m_t.stats_many(
                [np.arange(i * L.WINDOW, (i + 1) * L.WINDOW) for i in range(L.N_WINDOWS)]))
        test_stats = np.array(test_stats)

        print(f"\n=== {method} (d={ctl.shape[1]}) ===")
        for name, s in [("control windows", control_stats), ("test windows  ", test_stats)]:
            print("  %s n=%3d  mean %+.6f  sd %.6f  p50 %+.6f  p95 %+.6f  p99 %+.6f  max %+.6f"
                  % (name, len(s), s.mean(), s.std(ddof=1), np.percentile(s, 50),
                     np.percentile(s, 95), np.percentile(s, 99), s.max()))
        mu, sd = control_stats.mean(), control_stats.std(ddof=1)
        z_test = (test_stats - mu) / sd
        print("  z of test windows vs control null: mean %+.2f  sd %.2f  p95 %+.2f  max %+.2f"
              % (z_test.mean(), z_test.std(ddof=1), np.percentile(z_test, 95), z_test.max()))
        print("  skew(control) %.2f  skew(test) %.2f"
              % (float(((control_stats - mu) ** 3).mean() / sd ** 3),
                 float(((test_stats - test_stats.mean()) ** 3).mean() / test_stats.std(ddof=1) ** 3)))


if __name__ == "__main__":
    main()
