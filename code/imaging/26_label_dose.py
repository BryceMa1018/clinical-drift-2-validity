"""Label-shift dose-response: how much prevalence change does each detector need?

The gamma sweep gives a dose-response for acquisition drift; this gives the
matching one for label-prior drift, so the paper can present both families on the
same footing instead of one strong drift and one anecdote.

Windows 1-5 keep the natural Effusion prevalence (4.4%); windows 6-10 are drawn at
a target prevalence. Pixels are untouched.

Run:  python 26_label_dose.py [--repeats 30]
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
BASE_PREV = 0.0443
TARGETS = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
METHODS = ["TAE", "BBSD"]


def feats(V, method, key):
    return V[f"t_{key}"] if method == "TAE" else V[f"p_{key}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--perm", type=int, default=100)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for method in METHODS:
        for r in range(args.repeats):
            rng = np.random.default_rng(11000 + r)
            ctl = feats(V, method, "control")
            ref = ctl[rng.permutation(len(ctl))][:N_REF]
            base_all = feats(V, method, "test_syn")
            p0 = rng.permutation(len(base_all))
            base = base_all[p0]
            y_all = y_eff[p0]
            shadow = base[:SHADOW]
            mon = np.arange(SHADOW, len(base))

            m_sh = L.MMD(ref, shadow)
            rng_s = np.random.default_rng(11000 + r + 1)
            draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False))
                              for _ in range(200)])
            mu, sd = float(draws.mean()), float(draws.std(ddof=1))
            h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=N_WIN)

            m_mon = L.MMD(ref, base, gamma=m_sh.gamma)
            y_mon = y_all[mon]
            pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]

            for target in TARGETS:
                rng_l = np.random.default_rng(11000 + r + int(1000 * target))
                wins = []
                for w in range(N_WIN):
                    prev = BASE_PREV if w < ONSET else target
                    k = int(round(prev * WIN))
                    wins.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                                rng_l.choice(neg, WIN - k, replace=False)]))
                wrows = [mon[x] for x in wins]
                st = m_mon.stats_many(wrows)
                up, dn = L.cusum(st, mu, sd)
                stat = np.maximum(up, -dn)
                alarm = int(np.argmax(stat > h)) + 1 if np.any(stat > h) else None
                disc = L.mmd_permutation(ref, np.vstack([base[x] for x in wrows]),
                                         n_perm=args.perm, seed=11000 + r)
                records.append({"method": method, "prevalence": target, "repeat": r,
                                "p": disc["p_value"], "alarm": alarm,
                                "delay": None if alarm is None else max(0, alarm - 1 - ONSET)})
            if (r + 1) % 10 == 0:
                print("  %-5s %d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "label_dose_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Label-shift dose-response", "",
             f"{args.repeats} repeats, shadow {SHADOW}, {N_WIN} windows x {WIN}, q99, "
             f"baseline prevalence {BASE_PREV:.3f}", "",
             "| target prevalence | TAE det | TAE alarm (delay) | BBSD det | BBSD alarm (delay) |",
             "|---|---|---|---|---|"]
    for t in TARGETS:
        cells = []
        for m in METHODS:
            rows = [x for x in records if x["method"] == m and abs(x["prevalence"] - t) < 1e-9]
            det = np.mean([x["p"] < L.ALPHA for x in rows])
            al = np.mean([x["alarm"] is not None for x in rows])
            d = [x["delay"] for x in rows if x["delay"] is not None]
            cells.append("%.0f%%" % (100 * det))
            cells.append("%.0f%% (%s)" % (100 * al, "-" if not d else "%.0f" % np.median(d)))
        lines.append("| %.2f | %s | %s | %s | %s |" % (t, *cells))
    with open(os.path.join(HERE, "RESULTS_LABEL_DOSE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
