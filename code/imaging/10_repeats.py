"""Phase 1 — repeat the whole detection experiment 10x and report rates, not anecdotes.

Every repeat re-draws:
  * which 1,500 control rows are the reference (the other 1,500 stay Phase-I),
  * the permutation of the 3,000 test patients into windows,
  * for the label-prior regime, which patients land in each window.

For each (method, regime) we report the detection rate, the median delay, and the
spread of the discrete MMD^2. A null stream gives the false-alarm rate.

Run:  python 10_repeats.py [--repeats 10] [--perm 300]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")

REGIMES = ["strong", "mild", "label"]
METHODS = ["TAE", "BBSD", "JOINT"]


def features_for(method: str, V) -> dict:
    if method == "TAE":
        ctl, base, g70, g90 = V["t_control"], V["t_test_syn"], V["t_test_gamma070"], V["t_test_gamma090"]
    elif method == "BBSD":
        ctl, base, g70, g90 = V["p_control"], V["p_test_syn"], V["p_test_gamma070"], V["p_test_gamma090"]
    else:
        ctl = V["t_control"]
        mu_t, sd_t = ctl.mean(0), ctl.std(0) + 1e-8
        mu_p, sd_p = V["p_control"].mean(0), V["p_control"].std(0) + 1e-8

        def z(a):
            return np.hstack([(a[0] - mu_t) / sd_t, (a[1] - mu_p) / sd_p])
        ctl = z((V["t_control"], V["p_control"]))
        base = z((V["t_test_syn"], V["p_test_syn"]))
        g70 = z((V["t_test_gamma070"], V["p_test_gamma070"]))
        g90 = z((V["t_test_gamma090"], V["p_test_gamma090"]))
        return {"control": ctl, "base": base, "g70": g70, "g90": g90}
    return {"control": ctl, "base": base, "g70": g70, "g90": g90}


def one_repeat(F: dict, y_eff: np.ndarray, seed: int, n_perm: int) -> dict:
    rng = np.random.default_rng(seed)
    pc = rng.permutation(len(F["control"]))
    Fc = F["control"][pc]
    ref, pool_c = Fc[: L.N_REF], Fc[L.N_REF:]

    pt = rng.permutation(len(F["base"]))
    base, g70, g90 = F["base"][pt], F["g70"][pt], F["g90"][pt]

    # ---- control reference + Phase-I null distribution
    m_null = L.MMD(ref, pool_c)
    rng_n = np.random.default_rng(seed * 7 + 1)
    null_stats = np.array([m_null.stat(rng_n.choice(len(pool_c), L.WINDOW, replace=False))
                           for _ in range(200)])

    res = {}
    win = [np.arange(i * L.WINDOW, (i + 1) * L.WINDOW) for i in range(L.N_WINDOWS)]

    for regime in ["strong", "mild"]:
        g = g70 if regime == "strong" else g90
        m_b = L.MMD(ref, base, gamma=m_null.gamma)
        m_g = L.MMD(ref, g, gamma=m_null.gamma)
        stats = np.concatenate([m_b.stats_many(win[:L.ONSET]), m_g.stats_many(win[L.ONSET:])])
        X_stream = np.vstack([base[:L.ONSET * L.WINDOW], g[L.ONSET * L.WINDOW:]])
        disc = L.mmd_permutation(ref, X_stream, n_perm=n_perm, seed=seed)
        res[regime] = {"stats": stats, "disc": disc}

    # ---- label-prior regime: same rows, different patient mix
    # NOTE: base/g70/g90 are permuted, so the labels must be permuted the same way
    # before selecting positives, otherwise the enrichment silently does nothing.
    y_perm = y_eff[pt]
    pos, neg = np.where(y_perm == 1)[0], np.where(y_perm == 0)[0]
    rng_l = np.random.default_rng(seed * 13 + 5)
    lab_windows = []
    for w in range(L.N_WINDOWS):
        prev = 0.0443 if w < L.ONSET else 0.25
        k = int(round(prev * L.WINDOW))
        lab_windows.append(np.concatenate([rng_l.choice(pos, k, replace=False),
                                           rng_l.choice(neg, L.WINDOW - k, replace=False)]))
    m_l = L.MMD(ref, base, gamma=m_null.gamma)
    lab_stats = m_l.stats_many(lab_windows)
    X_stream = np.vstack([base[w] for w in lab_windows])
    disc = L.mmd_permutation(ref, X_stream, n_perm=n_perm, seed=seed)
    res["label"] = {"stats": lab_stats, "disc": disc}

    # ---- null stream (no drift at all)
    pn = rng.permutation(len(F["base"]))
    null_pool = F["base"][pn]
    m_ns = L.MMD(ref, null_pool, gamma=m_null.gamma)
    null_stream = m_ns.stats_many(win)
    res["null"] = {"stats": null_stream,
                   "spc": L.spc_detection(null_stream, null_stats)}

    for regime in REGIMES:
        res[regime]["spc"] = L.spc_detection(res[regime]["stats"], null_stats)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors", nargs="?", default=os.path.join(OUT, "vectors_xrv.npz"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--perm", type=int, default=300)
    args = ap.parse_args()

    V_PATH = args.vectors
    V = np.load(V_PATH, allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    y_eff = np.array([int("Effusion" in s.split("|")) for s in df["labels"]])

    raw = []
    for method in METHODS:
        F = features_for(method, V)
        for r in range(args.repeats):
            out = one_repeat(F, y_eff, seed=1000 + r, n_perm=args.perm)
            for regime in REGIMES + ["null"]:
                raw.append({
                    "method": method, "regime": regime, "repeat": r,
                    "mmd2": float(out[regime]["disc"]["mmd2"]) if regime != "null" else None,
                    "p": float(out[regime]["disc"]["p_value"]) if regime != "null" else None,
                    "alarm": out[regime]["spc"]["alarm_window"],
                    "delay": out[regime]["spc"]["delay"],
                })
            print("  %-6s repeat %2d/%d" % (method, r + 1, args.repeats), flush=True)

    with open(os.path.join(OUT, "repeats_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2)

    summary = {}
    lines = ["# 10-repeat experiment", "",
             f"repeats = {args.repeats}, permutations = {args.perm}, alpha = 0.05", "",
             "| method | regime | detection rate (p<0.05) | SPC alarm rate | median delay | mean MMD² ± sd |",
             "|---|---|---|---|---|---|"]
    for method in METHODS:
        for regime in REGIMES:
            rows = [x for x in raw if x["method"] == method and x["regime"] == regime]
            det = np.mean([x["p"] < 0.05 for x in rows])
            al = np.mean([x["alarm"] is not None for x in rows])
            delays = [x["delay"] for x in rows if x["delay"] is not None]
            med = float(np.median(delays)) if delays else None
            mm = np.array([x["mmd2"] for x in rows])
            summary[f"{method}|{regime}"] = {
                "detection_rate": float(det), "alarm_rate": float(al),
                "median_delay": med, "mmd2_mean": float(mm.mean()), "mmd2_sd": float(mm.std(ddof=1))}
            lines.append("| %s | %s | %.0f%% | %.0f%% | %s | %.4f ± %.4f |"
                         % (method, regime, 100 * det, 100 * al,
                            "—" if med is None else f"{med:.0f}",
                            mm.mean(), mm.std(ddof=1)))
    for method in METHODS:
        rows = [x for x in raw if x["method"] == method and x["regime"] == "null"]
        summary[f"{method}|null"] = {"false_alarm_rate": float(np.mean([x["alarm"] is not None for x in rows]))}
        lines.append("| %s | **null stream** | — | %.0f%% (false alarm) | — | — |"
                     % (method, 100 * np.mean([x["alarm"] is not None for x in rows])))

    with open(os.path.join(OUT, "repeats_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(HERE, "RESULTS_REPEATS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
