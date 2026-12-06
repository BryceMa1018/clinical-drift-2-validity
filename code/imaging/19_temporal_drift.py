"""Phase 3 — natural temporal drift along patient_id (an acquisition-time axis).

patient_id is not a random identifier: it tracks acquisition order, and the
original image geometry changes with it (mean width 2558 -> 2333 px across
deciles, a scanner generation change at patient ~26811). That gives us something
the synthetic experiments cannot: an **external ground truth** for when the data
actually changed.

Design
    reference : the first 400 test patients (patient_id order) - the era the
                model is deployed in
    stream    : the remaining 2600, kept in patient_id order, 13 windows x 200;
                the scanner generation changes inside the last window
    null      : 200 random 200-row draws from the same pool (no time structure)

If the detector is measuring real drift and not noise, its alarm should land
where the geometry actually changes.

Run:  python 19_temporal_drift.py [vectors.npz] [--repeats 10]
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

N_REF = 400
# WIN / N_WIN are set from the command line (see --win)
WIN = 200
N_WIN = 13
METHODS = ["TAE", "BBSD"]


def feats(V, method, key):
    if method == "TAE":
        return V[f"t_{key}"]
    if method == "BBSD":
        return V[f"p_{key}"]
    mu_t, sd_t = V["t_control"].mean(0), V["t_control"].std(0) + 1e-8
    mu_p, sd_p = V["p_control"].mean(0), V["p_control"].std(0) + 1e-8
    return np.hstack([(V[f"t_{key}"] - mu_t) / sd_t, (V[f"p_{key}"] - mu_p) / sd_p])


def main() -> None:
    global WIN, N_WIN
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors", nargs="?", default=os.path.join(OUT, "vectors_in.npz"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--win", type=int, default=WIN)
    args = ap.parse_args()
    WIN = args.win
    N_WIN = (3000 - N_REF) // WIN

    V = np.load(args.vectors, allow_pickle=True)
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)
    assert len(df) == 3000

    # original image geometry lives only in the raw annotation file
    raw = pd.read_csv(os.path.join(ROOT, "raw", "Data_Entry_2017_v2020.csv"))
    raw.columns = ["image", "labels_raw", "followup", "patient_id", "age", "sex", "view",
                   "w", "h", "sx", "sy"]
    df = df.drop(columns=[c for c in ("w", "h", "sx", "sy") if c in df.columns])
    df = df.merge(raw[["image", "w", "h", "sx", "sy"]], on="image", how="left")
    assert df["w"].notna().all()

    # per-window metadata: the external ground truth
    ref_rows = np.arange(N_REF)
    stream_rows = np.arange(N_REF, len(df))
    windows = [stream_rows[i * WIN:(i + 1) * WIN] for i in range(N_WIN)]
    meta = pd.DataFrame({
        "window": np.arange(1, N_WIN + 1),
        "pid_min": [int(df.loc[w, "patient_id"].min()) for w in windows],
        "pid_max": [int(df.loc[w, "patient_id"].max()) for w in windows],
        "mean_width": [float(df.loc[w, "w"].mean()) for w in windows],
        "mean_spacing": [float(df.loc[w, "sx"].mean()) for w in windows],
    })
    print(meta.to_string(index=False))

    results = {}
    for method in METHODS:
        X = feats(V, method, "test_syn")
        ref, pool = X[ref_rows], X[stream_rows]
        m = L.MMD(ref, pool)
        stream_stats = m.stats_many([w - N_REF for w in windows])

        alarms, deltas = [], []
        for r in range(args.repeats):
            rng = np.random.default_rng(500 + r)
            null_stats = np.array([m.stat(rng.choice(len(pool), WIN, replace=False))
                                   for _ in range(200)])
            mu, sd = float(null_stats.mean()), float(null_stats.std(ddof=1))
            h = L.cusum_threshold(null_stats, mu, sd, q=0.95, n_windows=N_WIN)
            up, dn = L.cusum(stream_stats, mu, sd)
            stat = np.maximum(up, -dn)
            alarms.append(int(np.argmax(stat > h)) + 1 if np.any(stat > h) else None)
            # null stream: same rows, random order
            perm = rng.permutation(len(pool))
            nstats = m.stats_many([perm[i * WIN:(i + 1) * WIN] for i in range(N_WIN)])
            up, dn = L.cusum(nstats, mu, sd)
            deltas.append(bool(np.any(np.maximum(up, -dn) > h)))

        results[method] = {
            "stream_stats": stream_stats.tolist(),
            "alarms": alarms,
            "null_alarm_rate": float(np.mean(deltas)),
            "mu": mu, "sd": sd, "h": h,
        }
        valid = [a for a in alarms if a is not None]
        print("\n%-5s MMD2 per window: %s" % (method, np.round(stream_stats, 5).tolist()))
        print("      alarms: %s | median %s | null-stream false alarms %.0f%%"
              % (alarms, np.median(valid) if valid else None, 100 * np.mean(deltas)))

    out = {"meta": meta.to_dict("records"), "results": results,
           "geometry_boundary_pid": int(df.loc[windows[0][0], "patient_id"])}
    with open(os.path.join(OUT, "temporal_drift.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    meta.to_csv(os.path.join(OUT, "temporal_windows.csv"), index=False)
    print("\nwrote outputs/temporal_drift.json")


if __name__ == "__main__":
    main()
