"""Phase 3 — dose-response: how much drift can each detector see?

gamma in {1.00, 0.95, 0.90, 0.85, 0.80, 0.70}. gamma=1.00 is the drift-free
stream, so its "detection rate" is the false-alarm rate.

For every repeat the control split and the test permutation are drawn *once* and
reused across all levels, so the curve is a paired comparison (the same patients
sit in the same windows at every gamma).

Run:  python 12_dose_response.py [--repeats 10] [--perm 200]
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
FEAT = os.path.join(HERE, "xrv_features")

LEVELS = [(1.00, None), (0.95, "test_gamma095"), (0.90, "test_gamma090"),
          (0.85, "test_gamma085"), (0.80, "test_gamma080"), (0.70, "test_gamma070")]
METHODS = ["TAE", "BBSD", "JOINT"]


def load_set(name: str, V) -> tuple[np.ndarray, np.ndarray]:
    p = np.load(os.path.join(FEAT, f"{name}_cls.npy"))
    t = np.load(os.path.join(FEAT, f"{name}_tae.npy"))
    return p, t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--perm", type=int, default=200)
    args = ap.parse_args()

    ck = np.load(os.path.join(HERE, "models", "probe.npz"), allow_pickle=True)
    mu, sd, W, b = ck["mu"], ck["sd"], ck["W"], ck["b"]
    labels = [str(x) for x in ck["labels"]]

    probs, taes = {}, {}
    keys = ["control", "test_syn"] + [n for _, n in LEVELS if n]
    for key in dict.fromkeys(keys):
        cls, tae = load_set(key, None)
        probs[key] = 1.0 / (1.0 + np.exp(-(((cls - mu) / sd) @ W.T + b)))
        taes[key] = tae
    tae_mu, tae_sd = taes["control"].mean(0), taes["control"].std(0) + 1e-8
    for k in taes:
        taes[k] = (taes[k] - tae_mu) / tae_sd

    def feats(method, key):
        if method == "TAE":
            return taes[key]
        if method == "BBSD":
            return probs[key].astype(np.float32)
        return np.hstack([taes[key], probs[key]]).astype(np.float32)

    records = []
    for method in METHODS:
        ctl = feats(method, "control")
        base = feats(method, "test_syn")
        for r in range(args.repeats):
            rng = np.random.default_rng(2000 + r)
            pc = rng.permutation(len(ctl))
            Fc = ctl[pc]
            ref, pool_c = Fc[:L.N_REF], Fc[L.N_REF:]
            m_null = L.MMD(ref, pool_c)
            rng_n = np.random.default_rng((2000 + r) * 7 + 1)
            null_stats = np.array([m_null.stat(rng_n.choice(len(pool_c), L.WINDOW, replace=False))
                                   for _ in range(150)])
            # one permutation per repeat, reused by every level -> paired design
            perm = rng.permutation(len(base))
            b = base[perm]
            m_b = L.MMD(ref, b, gamma=m_null.gamma)
            win = [np.arange(i * L.WINDOW, (i + 1) * L.WINDOW) for i in range(L.N_WINDOWS)]

            for g, name in LEVELS:
                if name is None:
                    gam = b
                    m_g = m_b
                else:
                    gam = feats(method, name)[perm]
                    m_g = L.MMD(ref, gam, gamma=m_null.gamma)
                stats = np.concatenate([m_b.stats_many(win[:L.ONSET]),
                                        m_g.stats_many(win[L.ONSET:])])
                X_stream = np.vstack([b[:L.ONSET * L.WINDOW], gam[L.ONSET * L.WINDOW:]])
                disc = L.mmd_permutation(ref, X_stream, n_perm=args.perm, seed=2000 + r)
                spc = L.spc_detection(stats, null_stats)
                records.append({"method": method, "gamma": g, "repeat": r,
                                "mmd2": disc["mmd2"], "p": disc["p_value"],
                                "alarm": spc["alarm_window"], "delay": spc["delay"]})
            print("  %-6s repeat %2d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "dose_response_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    lines = ["# Dose-response (gamma sweep)", "",
             f"repeats = {args.repeats}, permutations = {args.perm}. gamma=1.00 is the "
             "drift-free stream (its rate is the false-alarm rate).", "",
             "| gamma | " + " | ".join(METHODS) + " |",
             "|---|" + "---|" * len(METHODS)]
    for g, _ in LEVELS:
        cells = []
        for m in METHODS:
            rows = [x for x in records if x["method"] == m and x["gamma"] == g]
            rate = np.mean([x["p"] < L.ALPHA for x in rows])
            cells.append("%.0f%%" % (100 * rate))
        lines.append("| %.2f | " % g + " | ".join(cells) + " |")
    with open(os.path.join(HERE, "RESULTS_DOSE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
