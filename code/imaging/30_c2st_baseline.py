"""Task 3 — a baseline detector, so "why MMD?" has an answer.

The baseline is a classifier two-sample test (C2ST): a linear probe is trained to
separate reference images from window images and its held-out AUC is used as the
window statistic in place of MMD^2. Under H0 the AUC is 0.5, so the same
standardise-then-CUSUM machinery applies, calibrated on the same shadow windows
with the same q99 rule.

The probe is solved in closed form (ridge) rather than by iterative logistic
regression: fitting 200 null windows plus 10 monitoring windows per replication
would otherwise dominate the runtime, and the AUC of a linear discriminant does
not need calibrated probabilities.

Run:  python 30_c2st_baseline.py [--repeats 30] [--draws 100]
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
LAM = 1.0
REGIMES = ["strong", "mild", "label"]
METHODS = ["TAE", "BBSD"]


def feats(V, method, key):
    return V[f"t_{key}"] if method == "TAE" else V[f"p_{key}"]


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def c2st_auc(ref: np.ndarray, win: np.ndarray, rng: np.random.Generator) -> float:
    """Held-out AUC of a ridge linear probe separating ref from win."""
    X = np.vstack([ref, win])
    y = np.concatenate([np.zeros(len(ref)), np.ones(len(win))])
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = ((X - mu) / sd).astype(np.float32)
    idx = rng.permutation(len(Z))
    half = len(Z) // 2
    tr, te = idx[:half], idx[half:]
    A = np.hstack([Z[tr], np.ones((len(tr), 1), dtype=np.float32)])
    R = LAM * np.eye(A.shape[1], dtype=np.float32)
    R[-1, -1] = 0.0
    w = np.linalg.solve(A.T @ A + R, A.T @ y[tr])
    s = np.hstack([Z[te], np.ones((len(te), 1), dtype=np.float32)]) @ w
    return auc(s, y[te])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--draws", type=int, default=100)
    args = ap.parse_args()

    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    records = []
    for method in METHODS:
        for r in range(args.repeats):
            rng = np.random.default_rng(13000 + r)
            ctl = feats(V, method, "control")
            ref = ctl[rng.permutation(len(ctl))][:N_REF]
            base_all = feats(V, method, "test_syn")
            p0 = rng.permutation(len(base_all))
            base = base_all[p0]
            y_all = y_eff[p0]
            shadow, mon = base[:SHADOW], np.arange(SHADOW, len(base))

            rng_s = np.random.default_rng(13000 + r + 1)
            draws = np.array([c2st_auc(ref, shadow[rng_s.choice(SHADOW, WIN, replace=False)], rng_s)
                              for _ in range(args.draws)])
            mu, sd = float(draws.mean()), float(draws.std(ddof=1))
            h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=N_WIN)

            perm = rng.permutation(len(mon))
            mrows = mon[perm]
            wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

            row = {"method": method, "repeat": r}
            for regime in REGIMES + ["null"]:
                if regime == "null":
                    pn = mon[np.random.default_rng(13000 + r + 3).permutation(len(mon))]
                    w = [base[pn[i * WIN:(i + 1) * WIN]] for i in range(N_WIN)]
                elif regime == "label":
                    y_mon = y_all[mrows]
                    pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]
                    rng_l = np.random.default_rng(13000 + r + 5)
                    w = []
                    for i in range(N_WIN):
                        prev = 0.0443 if i < ONSET else 0.25
                        k = int(round(prev * WIN))
                        sel = np.concatenate([rng_l.choice(pos, k, replace=False),
                                              rng_l.choice(neg, WIN - k, replace=False)])
                        w.append(base[mrows[sel]])
                else:
                    gkey = "test_gamma070" if regime == "strong" else "test_gamma090"
                    g = feats(V, method, gkey)[p0]
                    w = ([base[x] for x in wins[:ONSET]] +
                         [g[x] for x in wins[ONSET:]])
                stats = np.array([c2st_auc(ref, wi, rng) for wi in w])
                up, dn = L.cusum(stats, mu, sd)
                stat = np.maximum(up, -dn)
                alarm = int(np.argmax(stat > h)) + 1 if np.any(stat > h) else None
                row[regime] = {"alarm": alarm,
                               "delay": None if alarm is None else max(0, alarm - 1 - ONSET)}
            records.append(row)
            print("  %-5s %d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "c2st_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Baseline: classifier two-sample test (C2ST)", "",
             f"{args.repeats} repeats, {args.draws} shadow draws, same windows / "
             f"shadow / q99 rule as the MMD detector", "",
             "| method | regime | alarm rate | median delay |", "|---|---|---|---|"]
    for method in METHODS:
        for regime in REGIMES + ["null"]:
            rows = [x for x in records if x["method"] == method]
            alarms = [x[regime]["alarm"] for x in rows]
            delays = [x[regime]["delay"] for x in rows if x[regime]["delay"] is not None]
            lines.append("| %s | %s | %.0f%% | %s |"
                         % (method, regime, 100 * np.mean([a is not None for a in alarms]),
                            "-" if not delays else "%.0f" % np.median(delays)))
    with open(os.path.join(HERE, "RESULTS_C2ST.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
