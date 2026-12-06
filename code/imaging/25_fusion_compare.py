"""Fair comparison of the two fusion strategies under one protocol.

    concat  : z-score both blocks, concatenate, one MMD^2, one CUSUM
    max-z   : separate MMD^2 per block, standardise each against its own paired
              shadow null, take the per-window maximum, one CUSUM

Both run on the same windows, the same shadow period (1500 rows), the same 10
windows x 150 images, and the same q99 threshold rule, so the only difference is
the fusion itself. This is the comparison the earlier tables were missing: the
"concat is slower" observation came from a different configuration.

Run:  python 25_fusion_compare.py [--repeats 50]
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
ONSET = 5
REGIMES = ["strong", "mild", "label"]


def blocks(V, key):
    return V[f"t_{key}"], V[f"p_{key}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=50)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    # concatenated features: standardise on control, then join
    mu_t, sd_t = V["t_control"].mean(0), V["t_control"].std(0) + 1e-8
    mu_p, sd_p = V["p_control"].mean(0), V["p_control"].std(0) + 1e-8

    def cat(key):
        return np.hstack([(V[f"t_{key}"] - mu_t) / sd_t, (V[f"p_{key}"] - mu_p) / sd_p])

    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for r in range(args.repeats):
        rng = np.random.default_rng(9000 + r)
        pc = rng.permutation(len(V["t_control"]))
        ref_t, ref_p = V["t_control"][pc][:N_REF], V["p_control"][pc][:N_REF]
        ref_c = cat("control")[pc][:N_REF]

        p0 = rng.permutation(len(V["t_test_syn"]))
        t_all, p_all, c_all = V["t_test_syn"][p0], V["p_test_syn"][p0], cat("test_syn")[p0]
        y_all = y_eff[p0]
        shadow, mon = slice(0, SHADOW), np.arange(SHADOW, len(c_all))
        perm = rng.permutation(len(mon))
        mrows = mon[perm]
        wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

        # ---- max-z branch: paired shadow draws
        m_t = L.MMD(ref_t, t_all[shadow])
        m_p = L.MMD(ref_p, p_all[shadow])
        rng_s = np.random.default_rng(9001 + r)
        draws = np.array([(m_t.stat(i), m_p.stat(i)) for i in
                          (rng_s.choice(SHADOW, WIN, replace=False) for _ in range(200))])
        mu, sd = draws.mean(0), draws.std(0, ddof=1) + 1e-12
        fz = ((draws - mu) / sd).max(1)
        mu_f, sd_f = float(fz.mean()), float(fz.std(ddof=1))
        rng_b = np.random.default_rng(4242)
        maxima = []
        for _ in range(200):
            s = rng_b.choice(fz, N_WIN)
            up, dn = L.cusum(s, mu_f, sd_f)
            maxima.append(max(up.max(), -dn.min()))
        h_f = float(np.quantile(maxima, 0.99))

        # ---- concat branch: own shadow null
        m_c = L.MMD(ref_c, c_all[shadow])
        rng_c = np.random.default_rng(9002 + r)
        cdraws = np.array([m_c.stat(rng_c.choice(SHADOW, WIN, replace=False)) for _ in range(200)])
        mu_c, sd_c = float(cdraws.mean()), float(cdraws.std(ddof=1))
        h_c = L.cusum_threshold(cdraws, mu_c, sd_c, q=0.99, n_windows=N_WIN)

        m_tm = L.MMD(ref_t, t_all, gamma=m_t.gamma)
        m_pm = L.MMD(ref_p, p_all, gamma=m_p.gamma)
        m_cm = L.MMD(ref_c, c_all, gamma=m_c.gamma)

        row = {"repeat": r}
        for regime in REGIMES + ["null"]:
            if regime == "null":
                rng_n = np.random.default_rng(9003 + r)
                pn = mon[rng_n.permutation(len(mon))]
                w = [pn[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
                st, sp, sc = (m_tm.stats_many(w), m_pm.stats_many(w), m_cm.stats_many(w))
            elif regime == "label":
                rng_l = np.random.default_rng(9004 + r)
                y_mon = y_all[mon]
                pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]
                w = []
                for i in range(N_WIN):
                    prev = 0.0443 if i < ONSET else 0.25
                    k = int(round(prev * WIN))
                    w.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                             rng_l.choice(neg, WIN - k, replace=False)]))
                w = [mon[x] for x in w]
                st, sp, sc = (m_tm.stats_many(w), m_pm.stats_many(w), m_cm.stats_many(w))
            else:
                gkey = "test_gamma070" if regime == "strong" else "test_gamma090"
                tg, pg, cg = V[f"t_{gkey}"][p0], V[f"p_{gkey}"][p0], cat(gkey)[p0]
                mg_t = L.MMD(ref_t, tg, gamma=m_t.gamma)
                mg_p = L.MMD(ref_p, pg, gamma=m_p.gamma)
                mg_c = L.MMD(ref_c, cg, gamma=m_c.gamma)
                st = np.concatenate([m_tm.stats_many(wins[:ONSET]), mg_t.stats_many(wins[ONSET:])])
                sp = np.concatenate([m_pm.stats_many(wins[:ONSET]), mg_p.stats_many(wins[ONSET:])])
                sc = np.concatenate([m_cm.stats_many(wins[:ONSET]), mg_c.stats_many(wins[ONSET:])])

            zf = np.maximum((st - mu[0]) / sd[0], (sp - mu[1]) / sd[1])
            up, dn = L.cusum(zf, mu_f, sd_f)
            a_f = int(np.argmax(np.maximum(up, -dn) > h_f)) + 1 if np.any(np.maximum(up, -dn) > h_f) else None

            up, dn = L.cusum(sc, mu_c, sd_c)
            a_c = int(np.argmax(np.maximum(up, -dn) > h_c)) + 1 if np.any(np.maximum(up, -dn) > h_c) else None

            row[regime] = {"fused": a_f, "concat": a_c,
                           "delay_fused": None if a_f is None else max(0, a_f - 1 - ONSET),
                           "delay_concat": None if a_c is None else max(0, a_c - 1 - ONSET)}
        records.append(row)
        if (r + 1) % 5 == 0:
            print("  repeat %d/%d" % (r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "fusion_compare_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Fusion comparison under one protocol (leakage-free arm)", "",
             f"{args.repeats} repeats, shadow {SHADOW}, {N_WIN} windows x {WIN}, q99", "",
             "| stream | max-z alarm (delay) | concat alarm (delay) |", "|---|---|---|"]
    for regime in REGIMES + ["null"]:
        cells = []
        for key in ("fused", "concat"):
            alarms = [x[regime][key] for x in records]
            delays = [x[regime]["delay_" + key] for x in records if x[regime]["delay_" + key] is not None]
            cells.append("%.0f%% (%s)" % (100 * np.mean([a is not None for a in alarms]),
                                          "-" if not delays else "%.0f" % np.median(delays)))
        lines.append("| %s | %s | %s |" % (regime, *cells))
    with open(os.path.join(HERE, "RESULTS_FUSION_COMPARE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
