"""How big is the performative effect per window? Diagnostic before tuning.

Prints the per-window calibration error under no treatment, under treatment at
several strengths, and for the untreated subset. The point is to see the shift
against the between-window noise before committing to a parameter setting.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")

WIN, N_WIN = 150, 10


def ece(y, s, edges):
    b = np.digitize(s, edges[1:-1])
    tot, out = len(y), 0.0
    for k in range(len(edges) - 1):
        m = b == k
        n = int(m.sum())
        if n == 0:
            continue
        out += (n / tot) * abs(float(y[m].mean()) - float(s[m].mean()))
    return float(out)


def main() -> None:
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    names = [str(x) for x in ck["labels"]]
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y0 = df["labels"].str.contains("Effusion", regex=False).to_numpy().astype(int)
    s = V["p_test_syn"][:, names.index("Effusion")].astype(float)

    edges = np.quantile(s, [0, .2, .4, .6, .8, 1.0])
    rng = np.random.default_rng(7)

    for q, pi0, onset in ((0.5, 0.10, 6), (1.0, 0.10, 6), (1.0, 0.20, 3), (1.0, 0.30, 3)):
        pi = pi0 + (1 - pi0) / (1 + np.exp(-25.0 * (s - np.median(s[y0 == 1]))))
        p0 = rng.permutation(len(s))
        yy, ss, pp = y0[p0], s[p0], pi[p0]
        mon = np.arange(1500, 3000)
        rows = mon[rng.permutation(len(mon))]
        wins = [rows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

        A = np.zeros(len(ss), int)
        dep = np.concatenate(wins[onset:])
        A[dep] = (rng.random(len(dep)) < pp[dep]).astype(int)
        y_obs = yy.copy()
        tp = dep[(A[dep] == 1) & (yy[dep] == 1)]
        y_obs[tp[rng.random(len(tp)) < q]] = 0

        wref = np.array([np.mean(np.digitize(ss[:1500], edges[1:-1]) == k)
                         for k in range(len(edges) - 1)])

        def citl(y, x):
            """Stratified calibration deviation: per-bin (mean y - mean s),
            averaged with the reference bin weights. Removes the composition
            effect that a global average would suffer when the subset is
            selected on the score."""
            if len(y) == 0:
                return np.nan
            b = np.digitize(x, edges[1:-1])
            tot, wsum = 0.0, 0.0
            for k in range(len(edges) - 1):
                m = b == k
                if m.sum() == 0:
                    continue
                tot += wref[k] * (float(np.mean(y[m])) - float(np.mean(x[m])))
                wsum += wref[k]
            return tot / wsum if wsum else np.nan
        base = [citl(yy[w], ss[w]) for w in wins]
        nav = [citl(y_obs[w], ss[w]) for w in wins]
        cf = [citl(y_obs[w[A[w] == 0]], ss[w[A[w] == 0]]) for w in wins]
        print("q=%.1f pi0=%.2f onset=w%d  positives removed: %d of %d in treated windows"
              % (q, pi0, onset + 1, len(tp), int(yy[dep].sum())))
        print("   base ECE : " + " ".join("%.3f" % v for v in base))
        print("   naive ECE: " + " ".join("%.3f" % v for v in nav))
        print("   cf    ECE: " + " ".join("%.3f" % v for v in cf))
        pre = np.mean(nav[:onset])
        post = np.mean(nav[onset:])
        sd = np.std(nav, ddof=1)
        print("   naive pre %.3f -> post %.3f  (shift %.3f, window sd %.3f, z/window %.2f)"
              % (pre, post, post - pre, sd, (post - pre) / sd))
        prec = np.mean(cf[:onset])
        postc = np.mean(cf[onset:])
        print("   cf    pre %.3f -> post %.3f  (shift %.3f)\n" % (prec, postc, postc - prec))


if __name__ == "__main__":
    main()
