"""Dose-response on the leakage-free arm, with the shadow-period calibration.

Same protocol as 18_repeats_shadow (shadow 1500, 10 windows x 150, h at q99 of the
paired null), swept over gamma levels. The four new levels (0.91-0.94) sit inside
the cliff found earlier between 0.95 and 0.90.

Run:  python 23_dose_clean.py [--repeats 8] [--perm 100]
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
FEAT = os.path.join(HERE, "imagenet_features")
OUT = os.path.join(HERE, "outputs")

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
ONSET = 5
LEVELS = [("1.00", None), ("0.95", "test_gamma095"), ("0.94", "test_gamma094"),
          ("0.93", "test_gamma093"), ("0.92", "test_gamma092"), ("0.91", "test_gamma091"),
          ("0.90", "test_gamma090"), ("0.85", "test_gamma085"), ("0.80", "test_gamma080"),
          ("0.70", "test_gamma070")]
METHODS = ["TAE", "BBSD"]


def feats(V, method, key):
    return V[f"t_{key}"] if method == "TAE" else V[f"p_{key}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--perm", type=int, default=100)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for method in METHODS:
        base_all = feats(V, method, "test_syn")
        for r in range(args.repeats):
            rng = np.random.default_rng(8000 + r)
            ctl = feats(V, method, "control")
            ref = ctl[rng.permutation(len(ctl))][:N_REF]
            p0 = rng.permutation(len(base_all))
            base = base_all[p0]
            shadow = base[:SHADOW]
            mon = np.arange(SHADOW, len(base))
            m_sh = L.MMD(ref, shadow)
            rng_s = np.random.default_rng(8000 + r + 1)
            draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False)) for _ in range(200)])
            mu, sd = float(draws.mean()), float(draws.std(ddof=1))
            h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=N_WIN)

            perm = rng.permutation(len(mon))
            mrows = mon[perm]
            wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
            m_base = L.MMD(ref, base, gamma=m_sh.gamma)

            for gname, key in LEVELS:
                if key is None:
                    st = m_base.stats_many(wins)
                    X = np.vstack([base[w] for w in wins])
                else:
                    gam = feats(V, method, key)[p0]
                    m_g = L.MMD(ref, gam, gamma=m_sh.gamma)
                    st = np.concatenate([m_base.stats_many(wins[:ONSET]),
                                         m_g.stats_many(wins[ONSET:])])
                    X = np.vstack([base[w] for w in wins[:ONSET]] +
                                  [gam[w] for w in wins[ONSET:]])
                up, dn = L.cusum(st, mu, sd)
                stat = np.maximum(up, -dn)
                alarm = int(np.argmax(stat > h)) + 1 if np.any(stat > h) else None
                disc = L.mmd_permutation(ref, X, n_perm=args.perm, seed=8000 + r)
                records.append({"method": method, "gamma": float(gname), "repeat": r,
                                "p": disc["p_value"], "mmd2": disc["mmd2"],
                                "alarm": alarm,
                                "delay": None if alarm is None else max(0, alarm - 1 - ONSET)})
            print("  %-5s repeat %d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "dose_clean_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Dose-response (leakage-free arm, shadow-calibrated)", "",
             f"repeats = {args.repeats}, permutations = {args.perm}, "
             f"{N_WIN} windows x {WIN}, shadow {SHADOW}", "",
             "| gamma | TAE det | TAE alarm (delay) | BBSD det | BBSD alarm (delay) |",
             "|---|---|---|---|---|"]
    for gname, _ in LEVELS:
        g = float(gname)
        cells = []
        for m in METHODS:
            rows = [x for x in records if x["method"] == m and x["gamma"] == g]
            det = np.mean([x["p"] < L.ALPHA for x in rows])
            al = np.mean([x["alarm"] is not None for x in rows])
            d = [x["delay"] for x in rows if x["delay"] is not None]
            cells.append("%.0f%%" % (100 * det))
            cells.append("%.0f%% (%s)" % (100 * al, "-" if not d else "%.0f" % np.median(d)))
        lines.append("| %s | %s | %s | %s | %s |" % (gname, *cells))
    with open(os.path.join(HERE, "RESULTS_DOSE_CLEAN.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
