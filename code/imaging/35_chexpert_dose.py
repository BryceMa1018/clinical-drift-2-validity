"""CheXpert — replicate the acquisition dose-response at a second institution.

Protocol identical to the NIH run (reference 1,500, shadow 1,500, 10 windows x 150,
q99), with one correction specific to this site: the 6,000 CheXpert patients are a
single sample, so ref / shadow / monitoring are re-drawn *per replication* from the
pooled cohort. Splitting the cohort once into fixed halves produced a null that
rejected 40% of the time, purely because that one split happened to differ by ~2
standard errors on a few output dimensions; re-drawing the split restores
exchangeability by construction.

Also reports the raw cross-site distance (NIH reference vs CheXpert reference).

Run:  python 35_chexpert_dose.py [--repeats 30]
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CHX = os.path.join(HERE, "chexpert")

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
ONSET = 5
LEVELS = ["1.00", "0.95", "0.92", "0.91", "0.90", "0.85", "0.80", "0.70"]
METHODS = ["TAE", "BBSD"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--perm", type=int, default=150)
    args = ap.parse_args()

    C = np.load(os.path.join(OUT, "chex_vectors.npz"), allow_pickle=True)
    N = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)

    records = []
    for method in METHODS:
        pre = "t" if method == "TAE" else "p"
        pooled = {lv: np.vstack([C[f"{pre}_control_{lv}"], C[f"{pre}_test_{lv}"]])
                  for lv in LEVELS}
        n_all = len(pooled["1.00"])
        for r in range(args.repeats):
            rng = np.random.default_rng(15000 + r)
            perm = rng.permutation(n_all)
            ref = pooled["1.00"][perm[:N_REF]]
            shadow = pooled["1.00"][perm[N_REF:N_REF + SHADOW]]
            mon_rows = perm[N_REF + SHADOW:]
            base = pooled["1.00"][mon_rows]

            m_sh = L.MMD(ref, shadow)
            rng_s = np.random.default_rng(15000 + r + 1)
            draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False))
                              for _ in range(200)])
            mu, sd = float(draws.mean()), float(draws.std(ddof=1))
            h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=N_WIN)

            mp = rng.permutation(len(base))
            wins = [mp[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
            m_base = L.MMD(ref, base, gamma=m_sh.gamma)

            for lv in LEVELS:
                if lv == "1.00":
                    st = m_base.stats_many(wins)
                    X = np.vstack([base[w] for w in wins])
                else:
                    g = pooled[lv][mon_rows]
                    m_g = L.MMD(ref, g, gamma=m_sh.gamma)
                    st = np.concatenate([m_base.stats_many(wins[:ONSET]),
                                         m_g.stats_many(wins[ONSET:])])
                    X = np.vstack([base[w] for w in wins[:ONSET]] +
                                  [g[w] for w in wins[ONSET:]])
                up, dn = L.cusum(st, mu, sd)
                stat = np.maximum(up, -dn)
                alarm = int(np.argmax(stat > h)) + 1 if np.any(stat > h) else None
                disc = L.mmd_permutation(ref, X, n_perm=args.perm, seed=15000 + r)
                records.append({"method": method, "gamma": float(lv), "repeat": r,
                                "p": disc["p_value"], "alarm": alarm,
                                "delay": None if alarm is None else max(0, alarm - 1 - ONSET)})
            print("  %-5s %d/%d" % (method, r + 1, args.repeats), flush=True)

    cross = {}
    for method in METHODS:
        pre = "t" if method == "TAE" else "p"
        nih_ref = N[f"{pre}_control"][:N_REF]
        chx_ref = C[f"{pre}_control_1.00"][:N_REF]
        res = L.mmd_permutation(nih_ref, chx_ref, n_perm=300, seed=0)
        cross[method] = {"mmd2": res["mmd2"], "p": res["p_value"]}
        print("cross-site MMD (NIH vs CheXpert, %s): %.4f (p=%.4f)"
              % (method, res["mmd2"], res["p_value"]))

    with open(os.path.join(OUT, "chexpert_dose_raw.json"), "w", encoding="utf-8") as fh:
        json.dump({"records": records, "cross_site": cross}, fh, indent=2)

    lines = ["# CheXpert — acquisition dose-response at a second institution", "",
             f"{args.repeats} repeats, reference/shadow/monitoring re-drawn per replication "
             f"from the pooled cohort (1,500 / 1,500 / 10x150, q99)", "",
             "| gamma | TAE detect | TAE alarm | BBSD detect | BBSD alarm |",
             "|---|---|---|---|---|"]
    for lv in LEVELS:
        cells = []
        for m in METHODS:
            rows = [x for x in records if x["method"] == m and abs(x["gamma"] - float(lv)) < 1e-9]
            cells.append("%.0f%%" % (100 * np.mean([x["p"] < L.ALPHA for x in rows])))
            cells.append("%.0f%%" % (100 * np.mean([x["alarm"] is not None for x in rows])))
        lines.append(f"| {lv} | %s | %s | %s | %s |" % tuple(cells))
    lines += ["", "| cross-site MMD (NIH vs CheXpert) | MMD² | p |", "|---|---|---|"]
    for m, v in cross.items():
        lines.append("| %s | %.4f | %.4g |" % (m, v["mmd2"], v["p"]))
    with open(os.path.join(HERE, "RESULTS_CHEXPERT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
