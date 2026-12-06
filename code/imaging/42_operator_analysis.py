"""Detectability versus harm, across operators.

For each of the four non-intensity degradations (blur, noise, JPEG, downsampling)
this computes the same three quantities as the gamma analysis:

    distance   MMD^2 between the reference and the degraded stream
    detection  sequential alarm rate over repeated shadow-calibrated CUSUM runs
    harm       drop in macro AUROC on those same images

so that every operator — and the cross-site shift — can be placed on one
detectability-versus-harm plane.

Run:  python 42_operator_analysis.py [--repeats 30]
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
METHODS = ["TAE", "BBSD"]
OPS = ["blur", "noise", "jpeg", "down"]


def labels_and_probe():
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    return [str(x) for x in ck["labels"]], ck


def probs_for(X, ck):
    Z = (X - ck["mu"]) / ck["sd"]
    return (1.0 / (1.0 + np.exp(-(Z @ ck["W"].T + ck["b"])))).astype(np.float32)


def auc(scores, y):
    y = np.asarray(y).astype(int)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 20 or n0 < 20:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--perm", type=int, default=100)
    args = ap.parse_args()

    names, ck = labels_and_probe()
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_all = np.stack([df["labels"].str.contains(n, regex=False).to_numpy().astype(int) for n in names], axis=1)

    base_t = np.load(os.path.join(FEAT, "test_syn.npy"))
    base_p = probs_for(base_t, ck)
    clean_macro = float(np.mean([a for a in (auc(base_p[:, j], y_all[:, j]) for j in range(len(names)))
                                 if a is not None]))

    records = []
    for op in OPS:
        Xt = np.load(os.path.join(FEAT, f"test_op_{op}.npy"))
        Xp = probs_for(Xt, ck)

        # ---- harm
        per = {n: auc(Xp[:, j], y_all[:, j]) for j, n in enumerate(names)}
        valid = [v for v in per.values() if v is not None]
        macro = float(np.mean(valid))
        delta = macro - clean_macro

        # ---- distance (one fixed split is enough for the axis)
        rng0 = np.random.default_rng(777)
        ref_t = np.load(os.path.join(FEAT, "control.npy"))[rng0.permutation(3000)][:N_REF]
        ref_p = probs_for(ref_t, ck)
        dist = {}
        for tag, ref, X in (("TAE", ref_t, Xt), ("BBSD", ref_p, Xp)):
            d = L.mmd_permutation(ref, X[rng0.permutation(len(X))][:N_REF], n_perm=args.perm, seed=1)
            dist[tag] = float(d["mmd2"])

        # ---- detection
        for method in METHODS:
            pre = "t" if method == "TAE" else "p"
            ref = (ref_t if method == "TAE" else ref_p)
            base = (base_t if method == "TAE" else base_p)
            arr = (Xt if method == "TAE" else Xp)
            alarms = []
            for r in range(args.repeats):
                rng = np.random.default_rng(21000 + r)
                ref_r = ref[rng.permutation(len(ref))][:N_REF]
                p0 = rng.permutation(len(base))
                b, g = base[p0], arr[p0]
                shadow, mon = b[:SHADOW], np.arange(SHADOW, len(b))
                m_sh = L.MMD(ref_r, shadow)
                rng_s = np.random.default_rng(21000 + r + 1)
                draws = np.array([m_sh.stat(rng_s.choice(SHADOW, WIN, replace=False))
                                  for _ in range(200)])
                mu, sd = float(draws.mean()), float(draws.std(ddof=1))
                h = L.cusum_threshold(draws, mu, sd, q=0.99, n_windows=N_WIN)
                mrows = mon[rng.permutation(len(mon))]
                wins = [mrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
                m_b = L.MMD(ref_r, b, gamma=m_sh.gamma)
                m_g = L.MMD(ref_r, g, gamma=m_sh.gamma)
                st = np.concatenate([m_b.stats_many(wins[:ONSET]), m_g.stats_many(wins[ONSET:])])
                up, dn = L.cusum(st, mu, sd)
                alarms.append(bool(np.any(np.maximum(up, -dn) > h)))
            records.append({"operator": op, "method": method, "alarm_rate": float(np.mean(alarms)),
                            "mmd2": dist[method], "macro_auc": macro, "delta_macro": delta,
                            "effusion_auc": per.get("Effusion")})
            print("  %-6s %-5s alarm %.0f%%  MMD2 %.5f  dAUROC %+.4f"
                  % (op, method, 100 * np.mean(alarms), dist[method], delta), flush=True)

    out = {"clean_macro_auc": clean_macro, "records": records}
    with open(os.path.join(OUT, "operator_harm.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    lines = ["# Operator sweep: detectability vs harm", "",
             f"Clean macro AUROC = {clean_macro:.4f}; {args.repeats} repeats per operator", "",
             "| operator | MMD² (TAE) | TAE alarm | MMD² (BBSD) | BBSD alarm | Δ macro AUROC |",
             "|---|---|---|---|---|---|"]
    for op in OPS:
        t = next(r for r in records if r["operator"] == op and r["method"] == "TAE")
        b = next(r for r in records if r["operator"] == op and r["method"] == "BBSD")
        lines.append("| %s | %.5f | %.0f%% | %.5f | %.0f%% | %+.4f |"
                     % (op, t["mmd2"], 100 * t["alarm_rate"], b["mmd2"], 100 * b["alarm_rate"],
                        t["delta_macro"]))
    with open(os.path.join(HERE, "RESULTS_OPERATORS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
