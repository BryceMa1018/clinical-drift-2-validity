"""Task 1 — how much monitoring data is needed before drift becomes detectable?

Two questions, answered on the same LEAKAGE-FREE arm with the shadow-calibrated
CUSUM:

    (a) given a fixed budget of 1,500 monitored images, does the window size
        matter?  300x5, 150x10, 100x15, 75x20
    (b) given a fixed window size of 150, how many windows are enough?
        3, 5, 10  (450, 750, 1,500 images)

For each configuration we report the alarm rate on the mild acquisition drift
(gamma 0.90), on the label-prior drift (4.4% -> 25%), and the false-alarm rate on a
drift-free stream. This is the "how many images per week do I need" curve.

Run:  python 29_sample_size.py [--repeats 30]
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
ONSET_FRAC = 0.5
METHODS = ["TAE", "BBSD"]
# (label, window size, number of windows) — total monitored images = win * n
CONFIGS = [
    ("150 x 10 (1500 img)", 150, 10),
    ("150 x 5  (750 img)", 150, 5),
    ("150 x 3  (450 img)", 150, 3),
    ("300 x 5  (1500 img, coarse)", 300, 5),
    ("100 x 15 (1500 img, fine)", 100, 15),
    ("75  x 20 (1500 img, finest)", 75, 20),
]


def feats(V, method, key):
    return V[f"t_{key}"] if method == "TAE" else V[f"p_{key}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for method in METHODS:
        for r in range(args.repeats):
            rng = np.random.default_rng(12000 + r)
            ctl = feats(V, method, "control")
            ref = ctl[rng.permutation(len(ctl))][:N_REF]
            base_all = feats(V, method, "test_syn")
            g90_all = feats(V, method, "test_gamma090")
            p0 = rng.permutation(len(base_all))
            base, g90 = base_all[p0], g90_all[p0]
            y_all = y_eff[p0]
            shadow, mon = base[:SHADOW], np.arange(SHADOW, len(base))

            m_sh = L.MMD(ref, shadow)
            rng_s = np.random.default_rng(12000 + r + 1)
            # built once per replication: the pool does not depend on the config
            m_base = L.MMD(ref, base, gamma=m_sh.gamma)
            m_g = L.MMD(ref, g90, gamma=m_sh.gamma)

            for label, win, n_win in CONFIGS:
                onset = max(1, int(round(ONSET_FRAC * n_win)))
                total = win * n_win
                if total > len(mon):
                    continue
                # shadow null of the window statistic for THIS window size
                draws = np.array([m_sh.stat(rng_s.choice(SHADOW, win, replace=False))
                                  for _ in range(200)])
                mu, sd = float(draws.mean()), float(draws.std(ddof=1))
                h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=n_win)

                perm = rng.permutation(len(mon))
                mrows = mon[perm][:total]
                wins = [mrows[i * win:(i + 1) * win] for i in range(n_win)]

                st = np.concatenate([m_base.stats_many(wins[:onset]),
                                     m_g.stats_many(wins[onset:])])
                up, dn = L.cusum(st, mu, sd)
                stat = np.maximum(up, -dn)
                alarm = bool(np.any(stat > h))

                # label-prior drift on the same windows
                y_mon = y_all[mrows]
                pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]
                rng_l = np.random.default_rng(12000 + r + win)
                lw = []
                for i in range(n_win):
                    prev = 0.0443 if i < onset else 0.25
                    k = int(round(prev * win))
                    k = min(k, len(pos))
                    lw.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                              rng_l.choice(neg, win - k, replace=False)]))
                stl = m_base.stats_many([mrows[x] for x in lw])
                up, dn = L.cusum(stl, mu, sd)
                alarm_l = bool(np.any(np.maximum(up, -dn) > h))

                # null stream
                pn = rng.permutation(len(mon))
                nl = mon[pn][:total]
                stn = m_base.stats_many([nl[i * win:(i + 1) * win] for i in range(n_win)])
                up, dn = L.cusum(stn, mu, sd)
                false_alarm = bool(np.any(np.maximum(up, -dn) > h))

                records.append({"method": method, "config": label, "win": win, "n_win": n_win,
                                "total": total, "repeat": r,
                                "acq": alarm, "label": alarm_l, "null": false_alarm})
            if (r + 1) % 5 == 0:
                print("  %-5s %d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "sample_size_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Sample-size sensitivity (leakage-free arm, shadow-calibrated)", "",
             f"{args.repeats} repeats, reference {N_REF}, shadow {SHADOW}, q99", "",
             "| configuration | images | TAE: acq / label / FPR | BBSD: acq / label / FPR |",
             "|---|---|---|---|"]
    for label, win, n in CONFIGS:
        cells = []
        for m in METHODS:
            rows = [x for x in records if x["method"] == m and x["config"] == label]
            if not rows:
                cells.append("-")
                continue
            cells.append("%.0f%% / %.0f%% / %.0f%%"
                         % (100 * np.mean([x["acq"] for x in rows]),
                            100 * np.mean([x["label"] for x in rows]),
                            100 * np.mean([x["null"] for x in rows])))
        lines.append(f"| {label} | {win * n} | {cells[0]} | {cells[1]} |")
    with open(os.path.join(HERE, "RESULTS_SAMPLE_SIZE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
