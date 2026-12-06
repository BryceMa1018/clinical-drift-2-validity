"""Independent experiment: theoretical CUSUM limits, and a k sensitivity analysis.

Nothing here changes the results already in the paper. Two questions are answered
side by side:

  A. How does the analytic control limit (the integral-equation / convolution
     recursion implemented in MMD_SPC/spc.py, following Brook & Evans and Siegmund)
     compare with the bootstrap 99th percentile we actually used?

  B. Does the qualitative conclusion — input channel leads on acquisition drift,
     output channel leads on label-prior drift — survive other values of k?

The analytic limit is computed from a KDE of the standardised null draws and the
recursion

    P(u) = 1 - F(u + k) + integral_0^u P(u - x + k) f(x) dx,

which gives the stationary exceedance probability P(CUSUM > u). Inverting at alpha
gives the limit. Note that alpha is a *per-observation* tail probability, whereas the
quantity the paper reports is the probability of at least one alarm in a fixed
10-window stream, so the two are related by 1 - (1 - alpha)^10.

Run:  python 57_spc_theory_and_k.py [--repeats 30]
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from scipy import stats

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
ONSET = 5
K_GRID = [0.25, 0.5, 1.0]


# ---------------------------------------------------------------- A. analytic limit

def analytic_limit(z: np.ndarray, k: float, alpha: float,
                   u_max: float = 15.0, n_points: int = 1500,
                   tol: float = 1e-3, max_iter: int = 800) -> float:
    """Stationary CUSUM limit for exceedance probability ``alpha`` (integral equation).

    Follows the KDE + convolution recursion used in MMD_SPC/spc.py.
    """
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    kde = stats.gaussian_kde(z)
    grid = np.linspace(-u_max - k, u_max + k, n_points)
    dens = kde.evaluate(grid)

    def f(x):
        return np.interp(x, grid, dens, left=dens[0], right=dens[-1])

    zs = np.sort(z)

    def F(x):
        return np.searchsorted(zs, x, side="right") / len(zs)

    u = np.linspace(0.0, u_max, n_points)
    du = u[1] - u[0]
    p_old = 1.0 - F(u + k)
    kernel = f(u + k)
    for _ in range(max_iter):
        conv = np.convolve(p_old, kernel, mode="full")[:n_points] * du
        p_new = 1.0 - F(u + k) + conv
        if np.nanmax(np.abs(p_new - p_old)) < tol:
            break
        p_old = p_new
    order = np.argsort(p_new)
    return float(np.interp(alpha, p_new[order], u[order],
                           left=u[order][0], right=u[order][-1]))


# ---------------------------------------------------------------- helpers

def standardised_draws(ref, pool, rng, n_draws=200):
    m = L.MMD(ref, pool)
    draws = np.array([m.stat(rng.choice(len(pool), WIN, replace=False)) for _ in range(n_draws)])
    mu, sd = float(draws.mean()), float(draws.std(ddof=1))
    return (draws - mu) / sd, mu, sd, m


def bootstrap_limit(z_draws, k, q=0.99, n_boot=5000, seed=7):
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(n_boot):
        up, dn = L.cusum(rng.choice(z_draws, N_WIN, replace=True), 0.0, 1.0, k=k)
        maxima.append(max(up.max(), -dn.min()))
    return float(np.quantile(maxima, q))


def simulate_fpr(h, z_draws, k, n_streams=4000, seed=11):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_streams):
        up, dn = L.cusum(rng.choice(z_draws, N_WIN, replace=True), 0.0, 1.0, k=k)
        if max(up.max(), -dn.min()) > h:
            hits += 1
    return hits / n_streams


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y = df["labels"].str.contains("Effusion", regex=False).to_numpy().astype(int)
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)

    # ================= A. analytic vs bootstrap =================
    part_a = []
    for method in ("TAE", "BBSD"):
        pre = "t" if method == "TAE" else "p"
        ctl, base = V[f"{pre}_control"], V[f"{pre}_test_syn"]
        rng = np.random.default_rng(11000)
        ref = ctl[rng.permutation(len(ctl))][:N_REF]
        pool = base[rng.permutation(len(base))][:SHADOW]
        z, mu, sd, _ = standardised_draws(ref, pool, np.random.default_rng(11001))

        boot = bootstrap_limit(z, 0.5)
        for alpha in (0.05, 0.01, 0.001):
            h_a = analytic_limit(z, 0.5, alpha)
            fpr = simulate_fpr(h_a, z, 0.5)
            part_a.append({"method": method, "k": 0.5, "alpha": alpha,
                           "h_analytic": h_a, "h_bootstrap_q99": boot,
                           "simulated_fpr": fpr})
            print("  A  %-5s k=0.5  alpha=%.4f -> h=%.3f  (bootstrap q99 %.3f)  FPR %.2f%%"
                  % (method, alpha, h_a, boot, 100 * fpr), flush=True)
        fpr_boot = simulate_fpr(boot, z, 0.5)
        part_a.append({"method": method, "k": 0.5, "alpha": "bootstrap_q99",
                       "h_analytic": None, "h_bootstrap_q99": boot, "simulated_fpr": fpr_boot})
        print("  A  %-5s bootstrap q99 = %.3f -> FPR %.2f%%" % (method, boot, 100 * fpr_boot), flush=True)

    # ================= B. k sensitivity =================
    part_b = []
    for method in ("TAE", "BBSD"):
        pre = "t" if method == "TAE" else "p"
        ctl, base_all = V[f"{pre}_control"], V[f"{pre}_test_syn"]
        g90_all = V[f"{pre}_test_gamma090"]
        for r in range(args.repeats):
            rng = np.random.default_rng(11000 + r)
            ref = ctl[rng.permutation(len(ctl))][:N_REF]
            p0 = rng.permutation(len(base_all))
            b, g = base_all[p0], g90_all[p0]
            ym = y[p0]
            shadow, mon = b[:SHADOW], np.arange(SHADOW, len(b))

            m_sh = L.MMD(ref, shadow)
            rng_s = np.random.default_rng(11000 + r + 1)
            draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False))
                              for _ in range(200)])
            mu, sd = float(draws.mean()), float(draws.std(ddof=1))
            z_draws = (draws - mu) / sd

            m_b = L.MMD(ref, b, gamma=m_sh.gamma)
            m_g = L.MMD(ref, g, gamma=m_sh.gamma)
            mrows = mon[rng.permutation(len(mon))]
            wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

            st_acq = np.concatenate([m_b.stats_many(wins[:ONSET]), m_g.stats_many(wins[ONSET:])])
            z_acq = (st_acq - mu) / sd

            ymon = ym[mon]
            pos, neg = np.where(ymon == 1)[0], np.where(ymon == 0)[0]
            rng_l = np.random.default_rng(11000 + r + 5)
            idx = []
            for i in range(N_WIN):
                pp = 0.0443 if i < ONSET else 0.25
                k = int(round(pp * WIN))
                idx.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                           rng_l.choice(neg, WIN - k, replace=False)]))
            st_lab = m_b.stats_many([mon[x] for x in idx])
            z_lab = (st_lab - mu) / sd

            for kval in K_GRID:
                h = bootstrap_limit(z_draws, kval, q=0.99, n_boot=5000, seed=9000 + r)
                for name, zs in (("acquisition", z_acq), ("label", z_lab)):
                    up, dn = L.cusum(zs, 0.0, 1.0, k=kval)
                    alarm = bool(max(up.max(), -dn.min()) > h)
                    part_b.append({"method": method, "k": kval, "regime": name,
                                   "repeat": r, "h": h, "alarm": alarm})
            if (r + 1) % 10 == 0:
                print("  B  %-5s %d/%d" % (method, r + 1, args.repeats), flush=True)

    # ---- summaries
    lines = ["# Independent experiment: analytic CUSUM limits and k sensitivity", "",
             "## A. Analytic limit vs bootstrap percentile", "",
             "| channel | alpha (per obs) | implied P(alarm) over 10 windows | h analytic | FPR achieved |",
             "|---|---|---|---|---|"]
    for r in part_a:
        if r["alpha"] == "bootstrap_q99":
            continue
        lines.append("| %s | %.3f | %.1f%% | %.3f | %.2f%% |"
                     % (r["method"], r["alpha"], 100 * (1 - (1 - r["alpha"]) ** 10),
                        r["h_analytic"], 100 * r["simulated_fpr"]))
    lines += ["", "| channel | source | h | FPR achieved |", "|---|---|---|---|"]
    for r in part_a:
        if r["alpha"] == "bootstrap_q99":
            lines.append("| %s | bootstrap q99 (n_boot=5000) | %.3f | %.2f%% |"
                         % (r["method"], r["h_bootstrap_q99"], 100 * r["simulated_fpr"]))

    lines += ["", "## B. k sensitivity (alarm rate over %d replications)" % args.repeats, "",
              "| channel | k | acquisition | label prior 25% |", "|---|---|---|---|"]
    for method in ("TAE", "BBSD"):
        for kval in K_GRID:
            cells = []
            for regime in ("acquisition", "label"):
                sel = [x for x in part_b if x["method"] == method and x["k"] == kval
                       and x["regime"] == regime]
                cells.append("%.0f%%" % (100 * np.mean([x["alarm"] for x in sel])))
            lines.append("| %s | %.2f | %s | %s |" % (method, kval, cells[0], cells[1]))

    with open(os.path.join(OUT, "spc_experiment.json"), "w", encoding="utf-8") as fh:
        json.dump({"part_a": part_a, "part_b": part_b}, fh, indent=2)
    with open(os.path.join(HERE, "RESULTS_SPC_EXPERIMENT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
