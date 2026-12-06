"""Where does the gamma ladder start to hurt?

Traces the full ladder — from the mild levels used in the paper out to gamma 0.40
and 1.80 — measuring both the detector's distance (MMD^2 against the reference) and
the model's actual AUROC change, with patient-level paired bootstrap intervals.

The question is whether the "no harm" result is a property of the operator at the
strengths we chose, or of the operator in general. Either answer is useful: if harm
appears at some level, we can locate the onset on the distance axis and compare it
with the cross-site shift; if it never appears, the operator family is benign
throughout.

Run:  python 54_extreme_analysis.py [--reps 1000]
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
FEAT = os.path.join(HERE, "imagenet_features")

N_REF = 1500
LEVELS = [("0.95", "test_gamma095"), ("0.90", "test_gamma090"), ("0.85", "test_gamma085"),
          ("0.80", "test_gamma080"), ("0.70", "test_gamma070"), ("0.60", "test_gamma060"),
          ("0.50", "test_gamma050"), ("0.40", "test_gamma040"), ("1.40", "test_gamma140"),
          ("1.80", "test_gamma180")]


def auc(s, y):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 10 or n0 < 10:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro(P, Y, idx):
    v = [auc(P[idx, j], Y[idx, j]) for j in range(Y.shape[1])]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()

    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    names = [str(x) for x in ck["labels"]]
    V = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    Y = np.stack([df["labels"].str.contains(n, regex=False).to_numpy().astype(int)
                  for n in names], axis=1)

    def probs(X):
        Z = (X - ck["mu"]) / ck["sd"]
        return (1.0 / (1.0 + np.exp(-(Z @ ck["W"].T + ck["b"])))).astype(np.float32)

    base = probs(np.load(os.path.join(FEAT, "test_syn.npy")))
    levels = {}
    for g, key in LEVELS:
        X = np.load(os.path.join(FEAT, f"{key}.npy"))
        levels[g] = probs(X)

    # ---- distance against the reference, on the *pure* shifted sample (both channels)
    # A stream that is half clean and half drifted dilutes the distance, so every
    # family in Fig. 7 is measured the same way: reference vs a sample drawn entirely
    # from the shifted distribution.
    rng0 = np.random.default_rng(77)
    ctl = np.load(os.path.join(FEAT, "control.npy"))
    pc = rng0.permutation(len(ctl))
    ref_t = ctl[pc][:N_REF]
    ctl_f = np.load(os.path.join(FEAT, "control.npy"))
    ref_p = probs(ctl_f)[pc][:N_REF]
    V0 = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    ref_p = V0["p_control"][pc[:len(V0["p_control"])]][:N_REF]

    dist = {"TAE": {}, "BBSD": {}}
    for g, key in LEVELS:
        Xt = np.load(os.path.join(FEAT, f"{key}.npy"))
        Xp = probs(Xt)
        for tag, ref, X in (("TAE", ref_t, Xt), ("BBSD", ref_p, Xp)):
            acc = [L.mmd_permutation(ref, X[rng0.permutation(len(X))][:N_REF],
                                     n_perm=50, seed=k)["mmd2"] for k in range(3)]
            dist[tag][g] = float(np.mean(acc))

    # ---- harm with a paired patient bootstrap
    pid = df["patient_id"].to_numpy()
    uniq, cidx = np.unique(pid, return_inverse=True)
    clusters = [np.where(cidx == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(2027)
    full = np.arange(len(Y))

    rows = []
    base_full = macro(base, Y, full)
    for g in levels:
        point = macro(levels[g], Y, full) - base_full
        deltas = []
        for _ in range(args.reps):
            pick = rng.integers(0, len(clusters), len(clusters))
            idx = np.concatenate([clusters[k] for k in pick])
            deltas.append(macro(levels[g], Y, idx) - macro(base, Y, idx))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        rows.append({"gamma": float(g), "mmd2": dist["TAE"][g],
                     "mmd2_out": dist["BBSD"][g], "delta": point,
                     "lo": float(lo), "hi": float(hi),
                     "auroc": macro(levels[g], Y, full)})
        print("  gamma %-4s  MMD2 %.5f  dAUROC %+.4f  95%% CI [%+.4f, %+.4f]"
              % (g, dist["TAE"][g], point, lo, hi), flush=True)

    with open(os.path.join(OUT, "gamma_extended.json"), "w", encoding="utf-8") as fh:
        json.dump({"base_macro": base_full, "rows": rows}, fh, indent=2)

    lines = ["# The gamma ladder extended to the point of harm", "",
             f"Baseline macro AUROC {base_full:.4f}; {args.reps} paired patient-bootstrap replicates.", "",
             "| gamma | MMD^2 | AUROC | delta AUROC | 95% CI | excludes 0 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %.2f | %.5f | %.4f | %+.4f | %+.4f to %+.4f | %s |"
                     % (r["gamma"], r["mmd2"], r["auroc"], r["delta"], r["lo"], r["hi"],
                        "yes" if (r["lo"] > 0 or r["hi"] < 0) else "no"))
    with open(os.path.join(HERE, "RESULTS_GAMMA_EXTREME.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_GAMMA_EXTREME.md")


if __name__ == "__main__":
    main()
