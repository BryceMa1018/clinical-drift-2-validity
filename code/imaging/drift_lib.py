"""Shared detection core for the three test scripts.

Everything is exact-kernel MMD so the three feature spaces (TAE / BBSD / TAE+BBSD)
go through *identical* code and differ only in the numbers they are fed.

Two tests are produced for every feature space
----------------------------------------------
1. Discrete:  one two-sample permutation test, control reference vs the whole
   test set, reported as MMD^2 and a p-value.
2. Sequential: the test set is a stream of 10 windows x 300 images, windows 6-10
   drawn from the drifted copy of the same patients. A CUSUM-SPC runs on the
   window MMD^2 series, calibrated on held-out control windows (Phase-I), and
   reports the first alarm and the delay after the onset.

Phase-I calibration is deliberately *not* taken from the reference set: windows
that are subsets of the reference give MMD^2 ~ 0 with ~0 variance, which makes
any real window look like a huge shift (this is what broke the framework's SPC).
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

N_REF = 1500          # reference rows taken from control
N_WINDOWS = 10
WINDOW = 300          # 10 x 300 = 3000 test rows
ONSET = 5             # windows 6..10 are drifted (0-based index 5)
ALPHA = 0.05
N_PERM = 500
K = 0.5               # CUSUM allowance
# Null replications for the CUSUM threshold. The threshold is a 99th percentile of
# these maxima, so n_boot controls how well that percentile is resolved: with 200
# the estimate sits between the 2nd and 3rd largest value and carries ~10% sampling
# error, which inflated the realised false-alarm rate to ~2% against a nominal 1%.
# 5000 resolves it to within a few percent; see RESULTS_SPC_EXPERIMENT.md, where the
# resulting limit agrees with the analytic integral-equation solution to ~1%.
N_BOOT = 5000


# ---------------------------------------------------------------- kernels
def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = (A * A).sum(1)[:, None]
    b = (B * B).sum(1)[None, :]
    d2 = a + b - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def median_gamma(*blocks: np.ndarray, max_n: int = 3000) -> float:
    Z = np.vstack(blocks)
    if len(Z) > max_n:
        Z = Z[np.random.default_rng(0).choice(len(Z), max_n, replace=False)]
    d2 = _sq_dists(Z.astype(np.float32), Z.astype(np.float32))
    return 1.0 / float(np.median(d2[d2 > 0]))


def rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * _sq_dists(A, B), dtype=np.float32)


class MMD:
    """MMD^2 between a fixed reference and any index subset of a pool."""

    def __init__(self, X_ref: np.ndarray, X_pool: np.ndarray, gamma: float | None = None):
        self.X_ref = X_ref.astype(np.float32)
        self.X_pool = X_pool.astype(np.float32)
        self.gamma = gamma if gamma is not None else median_gamma(self.X_ref, self.X_pool)
        n = len(self.X_ref)
        K_rr = rbf(self.X_ref, self.X_ref, self.gamma)
        self.a = (K_rr.sum() - n) / (n * (n - 1))
        self.K_rc = rbf(self.X_ref, self.X_pool, self.gamma)
        self.K_cc = rbf(self.X_pool, self.X_pool, self.gamma)

    def stat(self, idx: np.ndarray) -> float:
        m = len(idx)
        if m < 2:
            return float("nan")
        c = self.K_rc[:, idx].mean()
        sub = self.K_cc[np.ix_(idx, idx)]
        b = (sub.sum() - np.trace(sub)) / (m * (m - 1))
        return float(self.a + b - 2.0 * c)

    def stats_many(self, index_sets: list[np.ndarray]) -> np.ndarray:
        return np.array([self.stat(i) for i in index_sets])


def mmd_permutation(X: np.ndarray, Y: np.ndarray, n_perm: int = N_PERM,
                    seed: int = 0) -> dict:
    """Two-sample MMD^2 with a permutation p-value (unbiased estimator)."""
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    gamma = median_gamma(X, Y)
    K = rbf(np.vstack([X, Y]), np.vstack([X, Y]), gamma)
    n1, n2 = len(X), len(Y)
    z = np.concatenate([np.ones(n1), np.zeros(n2)]).astype(np.float32)

    def stat(zz):
        w = 1.0 - zz
        a = float(zz @ (K @ zz))
        b = float(w @ (K @ w))
        c = float(zz @ (K @ w))
        return (a - n1) / (n1 * (n1 - 1)) + (b - n2) / (n2 * (n2 - 1)) - 2.0 * c / (n1 * n2)

    obs = stat(z)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        if stat(rng.permutation(z)) >= obs:
            hits += 1
    return {"mmd2": float(obs), "p_value": float((hits + 1) / (n_perm + 1)),
            "gamma": float(gamma), "n_ref": n1, "n_test": n2, "n_perm": n_perm}


# ---------------------------------------------------------------- SPC
def cusum(series: np.ndarray, mu: float, sigma: float, k: float = K):
    up = np.zeros(len(series))
    dn = np.zeros(len(series))
    s_up = s_dn = 0.0
    for i, v in enumerate(series):
        z = (v - mu) / sigma
        s_up = max(0.0, s_up + z - k)
        s_dn = min(0.0, s_dn + z + k)
        up[i], dn[i] = s_up, s_dn
    return up, dn


def cusum_threshold(null_series: list[float] | np.ndarray, mu: float, sigma: float,
                    n_boot: int = N_BOOT, seed: int = 1, q: float = 0.95,
                    n_windows: int = N_WINDOWS) -> float:
    """95th percentile of the null CUSUM maximum.

    ``null_series`` must be *i.i.d. draws from the null distribution* (random
    windows of the held-out control pool), not a handful of fixed windows: with
    only 5 distinct values the bootstrap cannot reproduce the between-window
    spread and the threshold comes out far too small.
    """
    null_series = np.asarray(null_series)
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(n_boot):
        series = rng.choice(null_series, n_windows, replace=True)
        up, dn = cusum(series, mu, sigma)
        maxima.append(max(up.max(), -dn.min()))
    return float(np.quantile(maxima, q))


def spc_detection(window_stats: np.ndarray, null_stats: np.ndarray,
                  onset: int = ONSET) -> dict:
    mu = float(np.mean(null_stats))
    sigma = float(np.std(null_stats, ddof=1))
    sigma = sigma if sigma > 0 else 1e-12
    h = cusum_threshold(list(null_stats), mu, sigma)
    up, dn = cusum(window_stats, mu, sigma)
    stat = np.maximum(up, -dn)
    alarm = int(np.argmax(stat > h)) if np.any(stat > h) else None
    return {
        "mu": mu, "sigma": sigma, "k": K, "h": h,
        "z": ((window_stats - mu) / sigma).tolist(),
        "cusum_up": up.tolist(), "cusum_dn": dn.tolist(),
        "alarm_window": None if alarm is None else alarm + 1,
        "delay": None if alarm is None else max(0, alarm - onset),
        "false_alarm_before_onset": bool(np.any(stat[:onset] > h)),
    }


# ---------------------------------------------------------------- streams
def stream_indices(rows_per_window: int = WINDOW) -> dict:
    """Row indices into the aligned test_syn / gamma arrays for each stream."""
    n = N_WINDOWS * rows_per_window
    base = np.arange(n)
    windows = [base[i * rows_per_window:(i + 1) * rows_per_window] for i in range(N_WINDOWS)]
    rng = np.random.default_rng(7)
    perm = rng.permutation(n)
    null_windows = [perm[i * rows_per_window:(i + 1) * rows_per_window] for i in range(N_WINDOWS)]
    return {"windows": windows, "null_windows": null_windows}


def run_feature_space(name: str, F_control: np.ndarray, F_test: np.ndarray,
                      F_gamma: np.ndarray, fname: str | None = None) -> dict:
    """Run the discrete test and both sequential streams for one feature space.

    Rows are randomised before splitting. The arrays are in patient_id order,
    which is an acquisition-time axis: taking ``[:1500]`` as the reference and
    ``[1500:]`` as the calibration pool would put the two groups in different
    eras and make "control vs control" look like a large drift (MMD^2 0.053 >
    the 0.014 measured between control and test).
    """
    rng = np.random.default_rng(42)
    pc = rng.permutation(len(F_control))
    Fc = F_control[pc]
    ref, pool_control = Fc[:N_REF], Fc[N_REF:]

    pt = rng.permutation(len(F_test))
    Ft, Fg = F_test[pt], F_gamma[pt]

    windows = [np.arange(i * WINDOW, (i + 1) * WINDOW) for i in range(N_WINDOWS)]

    # ---------- 1. discrete two-sample test on the monitored stream
    X_stream = np.vstack([Ft[:ONSET * WINDOW], Fg[ONSET * WINDOW:]])
    discrete = mmd_permutation(ref, X_stream)

    # ---------- 2. sequential streams
    # Null distribution of the window statistic: random 300-row windows drawn
    # from the held-out control pool (independent of the reference).
    m_null = MMD(ref, pool_control)
    rng2 = np.random.default_rng(11)
    n_draws = 300
    null_stats = np.array([m_null.stat(rng2.choice(len(pool_control), WINDOW, replace=False))
                           for _ in range(n_draws)])

    # monitoring stream: windows 1-5 clean, 6-10 drifted
    pool_test = np.vstack([Ft[:ONSET * WINDOW], Fg[ONSET * WINDOW:]])
    m_test = MMD(ref, pool_test, gamma=m_null.gamma)
    stream_stats = m_test.stats_many(windows)

    # null stream: all clean, same window count, fresh random order
    pn = rng.permutation(len(F_test))
    pool_null_test = F_test[pn]
    m_nullstream = MMD(ref, pool_null_test, gamma=m_null.gamma)
    null_stream_stats = m_nullstream.stats_many(windows)

    res = {
        "space": name,
        "n_features": int(F_control.shape[1]),
        "discrete": discrete,
        "null_draws": null_stats.tolist(),
        "stream_stats": stream_stats.tolist(),
        "null_stream_stats": null_stream_stats.tolist(),
        "spc_drift": spc_detection(stream_stats, null_stats),
        "spc_null": spc_detection(null_stream_stats, null_stats),
    }
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{fname or name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"[{name}] d={res['n_features']} discrete MMD2={discrete['mmd2']:.4f} "
          f"p={discrete['p_value']:.4f} | SPC alarm={res['spc_drift']['alarm_window']} "
          f"delay={res['spc_drift']['delay']} FA_before={res['spc_drift']['false_alarm_before_onset']} "
          f"| null-stream alarm={res['spc_null']['alarm_window']}", flush=True)
    return res


def run_index_stream(name: str, F_control: np.ndarray, F_pool: np.ndarray,
                     windows: list[np.ndarray], null_windows: list[np.ndarray],
                     fname: str | None = None) -> dict:
    """Same tests as ``run_feature_space`` but the windows are explicit index sets.

    Needed for label-prior drift, where the *rows* change between windows while
    every pixel stays identical: the drift lives in which patients are in the
    window, not in how they were imaged.
    """
    rng = np.random.default_rng(42)
    pc = rng.permutation(len(F_control))
    Fc = F_control[pc]
    ref, pool_control = Fc[:N_REF], Fc[N_REF:]

    X_stream = np.vstack([F_pool[w] for w in windows])
    discrete = mmd_permutation(ref, X_stream)

    m_null = MMD(ref, pool_control)
    rng2 = np.random.default_rng(11)
    null_stats = np.array([m_null.stat(rng2.choice(len(pool_control), WINDOW, replace=False))
                           for _ in range(300)])

    m_pool = MMD(ref, F_pool, gamma=m_null.gamma)
    stream_stats = m_pool.stats_many(windows)
    null_stream_stats = m_pool.stats_many(null_windows)

    res = {
        "space": name,
        "n_features": int(F_control.shape[1]),
        "discrete": discrete,
        "null_draws": null_stats.tolist(),
        "stream_stats": stream_stats.tolist(),
        "null_stream_stats": null_stream_stats.tolist(),
        "spc_drift": spc_detection(stream_stats, null_stats),
        "spc_null": spc_detection(null_stream_stats, null_stats),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{fname or name}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"[{name}] d={res['n_features']} discrete MMD2={discrete['mmd2']:.5f} "
          f"p={discrete['p_value']:.4f} | SPC alarm={res['spc_drift']['alarm_window']} "
          f"delay={res['spc_drift']['delay']} | null-stream alarm={res['spc_null']['alarm_window']}",
          flush=True)
    return res
