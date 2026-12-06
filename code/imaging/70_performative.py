"""Simulated performative deployment — main run.

Treatment is triggered by the model's own score; treatment resolves a fraction of the
true positives, so those patients disappear from the observed label. Images and scores
never change, so both distribution channels are blind by construction. The question is
what the two calibration monitors do.

Statistic for the calibration channels: **stratified** calibration deviation

    D = sum_b w_b (mean(y | bin b) - mean(s | bin b)),   w_b from the reference

The stratification matters. Treatment is selected on the score, so the untreated
subset has a different score composition; a global average would move for that reason
alone. Averaging the per-bin deviations with reference weights removes the composition
effect and leaves only the genuine miscalibration.

Scenarios
    S1  performative only (model intact)          <- the headline cell
    S2  performative + real degradation (gamma 0.70 from onset)
    S3  null (no treatment, no degradation)

Run:  python 70_performative.py [--repeats 80]
"""

from __future__ import annotations

import argparse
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

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
ONSET = 3                     # treatment begins at window 4
PI0 = 0.20
QS = (0.5, 0.75, 1.0)
N_NULL_DRAWS = 200
N_BINS = 5
SCORE_GAIN = 2.0


def compliance(s, s50, slope=25.0, pi0=PI0):
    return pi0 + (1 - pi0) / (1 + np.exp(-slope * (s - s50)))


def stratified_dev(y, s, edges, wref):
    if len(y) == 0:
        return np.nan
    b = np.digitize(s, edges[1:-1])
    tot, wsum = 0.0, 0.0
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum() == 0:
            continue
        tot += wref[k] * (float(np.mean(y[m])) - float(np.mean(s[m])))
        wsum += wref[k]
    return tot / wsum if wsum else np.nan


def dev_series(windows, y, s, A, edges, wref, restrict):
    out = []
    for w in windows:
        sel = w[A[w] == 0] if restrict else w
        out.append(stratified_dev(y[sel], s[sel], edges, wref))
    return np.array(out)


def alarm(series, mu, sigma, h, onset):
    up, dn = L.cusum(series, mu, sigma, k=0.5)
    stat = np.maximum(up, -dn)
    hit = np.where(stat > h)[0]
    if len(hit) == 0:
        return None, None
    w = int(hit[0]) + 1
    return w, max(0, w - 1 - onset)


def auc(y, s):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 5 or n0 < 5:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=80)
    args = ap.parse_args()

    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    names = [str(x) for x in ck["labels"]]
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    j = names.index("Effusion")

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y0 = df["labels"].str.contains("Effusion", regex=False).to_numpy().astype(int)
    s_all = V["p_test_syn"][:, j].astype(float)
    s50 = float(np.median(s_all[y0 == 1]))
    pi_all = compliance(s_all, s50)
    print("median score %.3f | median among positives %.3f | mean compliance %.3f"
          % (np.median(s_all), s50, pi_all.mean()), flush=True)

    ctl_t, ctl_p = V["t_control"], V["p_control"]
    base_t, base_p = V["t_test_syn"], V["p_test_syn"]
    g70_t, g70_p = V["t_test_gamma070"], V["p_test_gamma070"]

    records = []
    for r in range(args.repeats):
        rng = np.random.default_rng(41000 + r)
        pc = rng.permutation(len(ctl_t))
        ref_t, ref_p = ctl_t[pc][:N_REF], ctl_p[pc][:N_REF]

        p0 = rng.permutation(len(base_t))
        bt, bp = base_t[p0], base_p[p0]
        gt, gp = g70_t[p0], g70_p[p0]
        yy, ss, pp = y0[p0], s_all[p0], pi_all[p0]

        shadow_bt, shadow_bp = bt[:SHADOW], bp[:SHADOW]
        mon = np.arange(SHADOW, len(bt))
        rows = mon[rng.permutation(len(mon))]
        wins = [rows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

        # treatment assignment (independent of the outcome given the score)
        A = np.zeros(len(bt), dtype=int)
        dep = np.concatenate(wins[ONSET:])
        A[dep] = (rng.random(len(dep)) < pp[dep]).astype(int)

        # score bins and their reference weights
        ref_s = ref_p[:, j]
        edges = np.quantile(ref_s, np.linspace(0, 1, N_BINS + 1))
        rb = np.digitize(ref_s, edges[1:-1])
        wref = np.array([np.mean(rb == k) for k in range(N_BINS)])

        # ---- distribution channels
        def build(ref, pool):
            m = L.MMD(ref, pool)
            d = np.array([m.stat(rng.choice(len(pool), WIN, replace=False))
                          for _ in range(N_NULL_DRAWS)])
            mu, sd = float(d.mean()), float(d.std(ddof=1))
            return m, mu, sd, L.cusum_threshold(d, mu, sd, q=0.99, n_windows=N_WIN)

        m_in, mu_in, sd_in, h_in = build(ref_t, shadow_bt)
        m_out, mu_out, sd_out, h_out = build(ref_p, shadow_bp)

        m_in_b = L.MMD(ref_t, bt, gamma=m_in.gamma)
        m_out_b = L.MMD(ref_p, bp, gamma=m_out.gamma)
        st_in_b = m_in_b.stats_many(wins)
        st_out_b = m_out_b.stats_many(wins)

        # S2: a genuine model fault. The images are untouched, the scores are
        # corrupted from the onset onwards, so discrimination and calibration both
        # degrade. This is the positive control for the performance monitor.
        bp_bad = bp.copy()
        bp_bad[dep, j] = np.clip(bp_bad[dep, j] * SCORE_GAIN, 1e-4, 1 - 1e-4)
        ss_bad = bp_bad[:, j]
        m_out_bad = L.MMD(ref_p, bp_bad, gamma=m_out.gamma)
        st_out_bad = m_out_bad.stats_many(wins)

        # ---- calibration channels: null from the shadow period (all untreated)
        # Each calibration monitor needs its own null. The counterfactual statistic is
        # computed on the untreated subset, which is smaller and therefore noisier, so
        # it must be calibrated on a subset of the same size and selection mechanism:
        # simulate the treatment draw inside the shadow window and keep A=0.
        sh_perm = np.arange(SHADOW)[rng.permutation(SHADOW)]
        nul_naive, nul_cf = [], []
        for _ in range(N_NULL_DRAWS):
            idx = sh_perm[rng.choice(SHADOW, WIN, replace=False)]
            nul_naive.append(stratified_dev(yy[idx], ss[idx], edges, wref))
            a_sim = rng.random(len(idx)) < pp[idx]
            keep = idx[~a_sim]
            nul_cf.append(stratified_dev(yy[keep], ss[keep], edges, wref))
        nul_naive = np.array(nul_naive)
        nul_cf = np.array(nul_cf)
        mn, sn = float(nul_naive.mean()), float(nul_naive.std(ddof=1))
        mc, sc = float(nul_cf.mean()), float(nul_cf.std(ddof=1))
        h_n = L.cusum_threshold(nul_naive, mn, sn, q=0.99, n_windows=N_WIN)
        h_c = L.cusum_threshold(nul_cf, mc, sc, q=0.99, n_windows=N_WIN)

        for q in QS:
            y_obs = yy.copy()
            tp = dep[(A[dep] == 1) & (yy[dep] == 1)]
            y_obs[tp[rng.random(len(tp)) < q]] = 0

            for scen in ("S1", "S2", "S3"):
                if scen == "S3":
                    yv, A_s = yy, np.zeros_like(A)
                else:
                    yv, A_s = y_obs, A
                st_in = st_in_b                      # images never change in S1/S2
                st_out = st_out_bad if scen == "S2" else st_out_b

                w_in, d_in = alarm(np.asarray(st_in), mu_in, sd_in, h_in, ONSET)
                w_out, d_out = alarm(np.asarray(st_out), mu_out, sd_out, h_out, ONSET)

                ss_use = ss_bad if scen == "S2" else ss
                naive = dev_series(wins, yv, ss_use, A_s, edges, wref, False)
                cf = dev_series(wins, yv, ss_use, A_s, edges, wref, True)
                w_n, d_n = alarm(naive, mn, sn, h_n, ONSET)
                w_c, d_c = alarm(cf, mc, sc, h_c, ONSET)

                mon_idx = np.concatenate(wins)
                records.append({
                    "repeat": r, "q": q, "scenario": scen,
                    "alarm_in": w_in, "alarm_out": w_out, "alarm_naive": w_n, "alarm_cf": w_c,
                    "delay_in": d_in, "delay_out": d_out, "delay_naive": d_n, "delay_cf": d_c,
                    "naive_pre": float(np.nanmean(naive[:ONSET])),
                    "naive_post": float(np.nanmean(naive[ONSET:])),
                    "cf_pre": float(np.nanmean(cf[:ONSET])),
                    "cf_post": float(np.nanmean(cf[ONSET:])),
                    "true_auc": auc(yy[mon_idx], ss[mon_idx]),
                    "obs_auc": auc(yv[mon_idx], (ss_bad if scen == "S2" else ss)[mon_idx]),
                    "obs_prev": float(yv[mon_idx].mean()),
                    "treated_frac": float(A_s[mon_idx].mean()),
                })
        if (r + 1) % 10 == 0:
            print("  repeat %d/%d" % (r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "performative_raw.json"), "w", encoding="utf-8") as fh:
        json.dump({"repeats": args.repeats, "pi0": PI0, "qs": list(QS), "onset": ONSET,
                   "s50": s50, "records": records}, fh, indent=2)

    lines = ["# Simulated performative deployment", "",
             f"{args.repeats} repeats; compliance pi0={PI0}, slope 25; onset at window "
             f"{ONSET+1}; effect q in {QS}.", "",
             "| q | scenario | true AUROC | observed AUROC | observed prev | treated frac |",
             "|---|---|---|---|---|---|"]
    for q in QS:
        for scen in ("S1", "S2", "S3"):
            sel = [x for x in records if x["scenario"] == scen and x["q"] == q]
            lines.append("| %.2f | %s | %.3f | %.3f | %.3f | %.2f |"
                         % (q, scen, np.mean([x["true_auc"] for x in sel]),
                            np.mean([x["obs_auc"] for x in sel]),
                            np.mean([x["obs_prev"] for x in sel]),
                            np.mean([x["treated_frac"] for x in sel])))
    lines += ["", "| q | scenario | input MMD | output MMD | naive calib | counterfactual |",
              "|---|---|---|---|---|---|"]
    for q in QS:
        for scen in ("S1", "S2", "S3"):
            sel = [x for x in records if x["scenario"] == scen and x["q"] == q]
            cells = ["%.0f%%" % (100 * np.mean([x[k] is not None for x in sel]))
                     for k in ("alarm_in", "alarm_out", "alarm_naive", "alarm_cf")]
            lines.append("| %.2f | %s | %s |" % (q, scen, " | ".join(cells)))
    with open(os.path.join(HERE, "RESULTS_PERFORMATIVE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
