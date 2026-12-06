"""Does a proper fusion rule beat the best single detector?

Concatenating the two feature blocks is scale-invariant (median-heuristic RBF), so
the 512-d block drowns the 14-d block and the joint detector can be *slower* than
BBSD alone. This script tests the alternative: standardise each detector's window
statistic against its own shadow null, take the per-window maximum, and run one
CUSUM on that.

The two statistics are computed on the same images, so they are correlated.
The threshold therefore has to come from *paired* shadow draws — drawing the two
nulls independently would make the maximum look rarer than it is and inflate the
false-alarm rate.

Run:  python 22_fusion_delay.py [vectors.npz] [--repeats 50]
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


def pair_stats(V, key):
    """(TAE features, BBSD features) for one set."""
    return V[f"t_{key}"], V[f"p_{key}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors", nargs="?", default=os.path.join(OUT, "vectors_in.npz"))
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--perm", type=int, default=150)
    args = ap.parse_args()

    V = np.load(args.vectors, allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for r in range(args.repeats):
        rng = np.random.default_rng(7000 + r)
        ctl_t, ctl_p = pair_stats(V, "control")
        pc = rng.permutation(len(ctl_t))                      # same rows for both blocks
        ref_t, ref_p = ctl_t[pc][:N_REF], ctl_p[pc][:N_REF]
        t_all, p_all = pair_stats(V, "test_syn")
        p0 = rng.permutation(len(t_all))
        t_all, p_all = t_all[p0], p_all[p0]
        y_all = y_eff[p0]

        shadow_slice = slice(0, SHADOW)
        mon = np.arange(SHADOW, len(t_all) - (len(t_all) - SHADOW) % WIN)

        # ---- paired shadow draws -> null of each statistic AND of their max
        m_t = L.MMD(ref_t, t_all[shadow_slice])
        m_p = L.MMD(ref_p, p_all[shadow_slice])
        rng_s = np.random.default_rng(7000 + r + 1)
        draws = []
        for _ in range(200):
            idx = rng_s.choice(SHADOW, WIN, replace=False)
            draws.append((m_t.stat(idx), m_p.stat(idx)))
        draws = np.array(draws)
        mu = draws.mean(0)
        sd = draws.std(0, ddof=1) + 1e-12
        z_draws = (draws - mu) / sd
        fused_draws = z_draws.max(1)
        mu_f, sd_f = float(fused_draws.mean()), float(fused_draws.std(ddof=1))
        rng_b = np.random.default_rng(4242)
        maxima = []
        for _ in range(200):
            s = rng_b.choice(fused_draws, N_WIN, replace=True)
            up, dn = L.cusum(s, mu_f, sd_f)
            maxima.append(max(up.max(), -dn.min()))
        h_fused = float(np.quantile(maxima, 0.99))

        # ---- monitoring stream
        m_tm = L.MMD(ref_t, t_all, gamma=m_t.gamma)
        m_pm = L.MMD(ref_p, p_all, gamma=m_p.gamma)
        windows = [mon[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

        def stats_for(gamma_features, regime):
            if regime == "label":
                rng_l = np.random.default_rng(7000 + r + 5)
                y_mon = y_all[mon]
                pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]
                wins = []
                for w in range(N_WIN):
                    prev = 0.0443 if w < ONSET else 0.25
                    k = int(round(prev * WIN))
                    wins.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                                rng_l.choice(neg, WIN - k, replace=False)]))
                return [mon[w] for w in wins]
            return windows

        row = {"repeat": r}
        for regime in REGIMES + ["null"]:
            if regime == "null":
                rng_n = np.random.default_rng(7000 + r + 9)
                perm = mon[rng_n.permutation(len(mon))]
                wins = [perm[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
                feats_t, feats_p = t_all, p_all
                gt, gp = m_tm, m_pm
            elif regime == "label":
                wins = stats_for(None, "label")
                feats_t, feats_p = t_all, p_all
                gt, gp = m_tm, m_pm
            else:
                wins = windows
                gt, gp = m_tm, m_pm

            if regime in ("strong", "mild"):
                gkey = "test_gamma070" if regime == "strong" else "test_gamma090"
                tg, pg = pair_stats(V, gkey)
                tg, pg = tg[p0], pg[p0]
                mg_t = L.MMD(ref_t, tg, gamma=m_t.gamma)
                mg_p = L.MMD(ref_p, pg, gamma=m_p.gamma)
                st = np.concatenate([gt.stats_many(wins[:ONSET]), mg_t.stats_many(wins[ONSET:])])
                sp = np.concatenate([gp.stats_many(wins[:ONSET]), mg_p.stats_many(wins[ONSET:])])
            else:
                st = gt.stats_many(wins)
                sp = gp.stats_many(wins)

            z = np.vstack([(st - mu[0]) / sd[0], (sp - mu[1]) / sd[1]])
            fused = z.max(0)
            up, dn = L.cusum(fused, fused_draws.mean(), fused_draws.std(ddof=1))
            stat = np.maximum(up, -dn)
            alarm = int(np.argmax(stat > h_fused)) + 1 if np.any(stat > h_fused) else None
            row[regime] = {"alarm": alarm,
                           "delay": None if alarm is None else max(0, alarm - 1 - ONSET)}
        records.append(row)
        print("  repeat %2d/%d" % (r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "fusion_delay_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Fused detector (max of standardised statistics)", "",
             f"{args.repeats} repeats, shadow {SHADOW}, {N_WIN} windows x {WIN}, h at q99 of the paired null", "",
             "| stream | alarm rate | median delay |", "|---|---|---|"]
    for regime in REGIMES + ["null"]:
        alarms = [x[regime]["alarm"] for x in records]
        delays = [x[regime]["delay"] for x in records if x[regime]["delay"] is not None]
        lines.append("| %s | %.0f%% | %s |"
                     % (regime, 100 * np.mean([a is not None for a in alarms]),
                        "-" if not delays else "%.0f" % np.median(delays)))
    with open(os.path.join(HERE, "RESULTS_FUSION_DELAY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
