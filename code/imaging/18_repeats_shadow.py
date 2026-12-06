"""Fix the false-alarm rate: Phase-I calibration from a shadow period of the SAME source.

Diagnosis (17_diagnose_fpr.py): windows drawn from the test split have ~34% larger
MMD^2 spread than windows drawn from the control split, for BBSD. Calibrating on
control therefore underestimates sigma, z runs hot and the CUSUM fires on noise.

The fix is the standard SPC one: keep a **shadow period** 鈥?data from the same
source as the monitored stream, before deployment, never monitored. Its windows
are exchangeable with the monitoring windows, so sigma is estimated on the right
scale.

Design here:
    control 1,500  -> reference (fixed)
    test[0:1000]   -> shadow: calibration only, never monitored
    test[1000:3000]-> monitored: 10 windows x 200 rows

Run:  python 18_repeats_shadow.py [vectors.npz] [--repeats 30] [--perm 300]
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
SHADOW = 1000  # overridden by --shadow
WIN = 200
N_WIN = 10
ONSET = 5
METHODS = ["TAE", "BBSD", "JOINT"]
REGIMES = ["strong", "mild", "label"]


def feats(method, V, key):
    if method == "TAE":
        return V[f"t_{key}"]
    if method == "BBSD":
        return V[f"p_{key}"]
    mu_t, sd_t = V["t_control"].mean(0), V["t_control"].std(0) + 1e-8
    mu_p, sd_p = V["p_control"].mean(0), V["p_control"].std(0) + 1e-8
    return np.hstack([(V[f"t_{key}"] - mu_t) / sd_t, (V[f"p_{key}"] - mu_p) / sd_p])


def one_repeat(V, method, y_eff, seed, n_perm):
    rng = np.random.default_rng(seed)
    ctl = feats(method, V, "control")
    base = feats(method, V, "test_syn")
    g70 = feats(method, V, "test_gamma070")
    g90 = feats(method, V, "test_gamma090")

    pc = rng.permutation(len(ctl))
    ref = ctl[pc][:N_REF]

    # Randomise BEFORE splitting shadow vs monitoring: the arrays are in
    # patient_id order, which is an acquisition-time axis, so a contiguous
    # [0:1000] shadow would sit in a different era and bias everything.
    p0 = rng.permutation(len(base))
    base, g70, g90 = base[p0], g70[p0], g90[p0]
    y_eff = y_eff[p0]

    # shadow period: same source, never monitored
    shadow = base[:SHADOW]
    monitor_rows = np.arange(SHADOW, len(base))
    rng_sh = np.random.default_rng(seed * 31 + 7)
    m_shadow = L.MMD(ref, shadow)
    shadow_draws = np.array([m_shadow.stat(
        rng_sh.choice(len(shadow), WIN, replace=False)) for _ in range(200)])

    mu, sigma = float(shadow_draws.mean()), float(shadow_draws.std(ddof=1))
    h = L.cusum_threshold(shadow_draws, mu, sigma, q=0.99)

    perm = rng.permutation(len(monitor_rows))
    rows = monitor_rows[perm]
    windows = [rows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]

    out = {}
    for regime, gkey in [("strong", g70), ("mild", g90)]:
        m_b = L.MMD(ref, base)
        m_g = L.MMD(ref, gkey, gamma=m_b.gamma)
        stats = np.concatenate([m_b.stats_many(windows[:ONSET]),
                                m_g.stats_many(windows[ONSET:])])
        X_stream = np.vstack([base[w] for w in windows[:ONSET]] +
                             [gkey[w] for w in windows[ONSET:]])
        disc = L.mmd_permutation(ref, X_stream, n_perm=n_perm, seed=seed)
        up, dn = L.cusum(stats, mu, sigma)
        stat = np.maximum(up, -dn)
        alarm = int(np.argmax(stat > h)) if np.any(stat > h) else None
        out[regime] = {"p": disc["p_value"], "mmd2": disc["mmd2"],
                       "alarm": None if alarm is None else alarm + 1,
                       "delay": None if alarm is None else max(0, alarm - ONSET)}

    # label-prior regime, sampled from the monitored rows only
    y_mon = y_eff[rows]
    pos, neg = np.where(y_mon == 1)[0], np.where(y_mon == 0)[0]
    rng_l = np.random.default_rng(seed * 13 + 5)
    lab_windows = []
    for w in range(N_WIN):
        prev = 0.0443 if w < ONSET else 0.25
        k = int(round(prev * WIN))
        lab_windows.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                           rng_l.choice(neg, WIN - k, replace=False)]))
    m_l = L.MMD(ref, base)
    stats = m_l.stats_many([rows[w] for w in lab_windows])
    X_stream = np.vstack([base[rows[w]] for w in lab_windows])
    disc = L.mmd_permutation(ref, X_stream, n_perm=n_perm, seed=seed)
    up, dn = L.cusum(stats, mu, sigma)
    stat = np.maximum(up, -dn)
    alarm = int(np.argmax(stat > h)) if np.any(stat > h) else None
    out["label"] = {"p": disc["p_value"], "mmd2": disc["mmd2"],
                    "alarm": None if alarm is None else alarm + 1,
                    "delay": None if alarm is None else max(0, alarm - ONSET)}

    # null stream: a different permutation of the same monitored rows, no drift
    rng_n = np.random.default_rng(seed * 17 + 3)
    nrows = monitor_rows[rng_n.permutation(len(monitor_rows))]
    m_n = L.MMD(ref, base)
    nstats = m_n.stats_many([nrows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)])
    up, dn = L.cusum(nstats, mu, sigma)
    stat = np.maximum(up, -dn)
    out["null"] = {"alarm": int(np.argmax(stat > h)) if np.any(stat > h) else None}
    return out


def main() -> None:
    global SHADOW, WIN, N_WIN
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors", nargs="?", default=os.path.join(OUT, "vectors_in.npz"))
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--perm", type=int, default=300)
    ap.add_argument("--shadow", type=int, default=SHADOW)
    ap.add_argument("--win", type=int, default=WIN)
    args = ap.parse_args()
    SHADOW, WIN = args.shadow, args.win
    N_WIN = (3000 - SHADOW) // WIN

    V = np.load(args.vectors, allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    raw = []
    for method in METHODS:
        for r in range(args.repeats):
            out = one_repeat(V, method, y_eff, seed=4000 + r, n_perm=args.perm)
            for regime in REGIMES + ["null"]:
                rec = {"method": method, "regime": regime, "repeat": r}
                rec.update({k: out[regime].get(k) for k in ("p", "mmd2", "alarm", "delay")})
                raw.append(rec)
            print("  %-6s %2d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "repeats_shadow_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2)

    lines = ["# Shadow-calibrated repeats", "",
             f"repeats={args.repeats}, permutations={args.perm}, windows 10x{WIN}, "
             f"reference {N_REF}, shadow {SHADOW}", "",
             "| method | regime | detection rate | SPC alarm rate | median delay |",
             "|---|---|---|---|---|"]
    for method in METHODS:
        for regime in REGIMES:
            rows = [x for x in raw if x["method"] == method and x["regime"] == regime]
            det = np.mean([x["p"] is not None and x["p"] < L.ALPHA for x in rows])
            al = np.mean([x["alarm"] is not None for x in rows])
            delays = [x["delay"] for x in rows if x["delay"] is not None]
            lines.append("| %s | %s | %.0f%% | %.0f%% | %s |"
                         % (method, regime, 100 * det, 100 * al,
                            "-" if not delays else "%.0f" % np.median(delays)))
        rows = [x for x in raw if x["method"] == method and x["regime"] == "null"]
        fpr = np.mean([x["alarm"] is not None for x in rows])
        lines.append("| %s | **null (FPR)** | - | %.0f%% | - |" % (method, 100 * fpr))
    with open(os.path.join(HERE, "RESULTS_REPEATS_SHADOW.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
