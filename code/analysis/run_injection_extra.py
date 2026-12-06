"""Two extra injected families, run with the same protocol as run_injection.py.

combo_default   GCS and urine output both charted as defaults -- a second damaging family,
                so the distance-versus-harm comparison is not anchored on one point.
chart_delay_6   the value recorded at hour t is really the value from t-6 -- a plumbing
                error that leaves AUROC almost unchanged while halving AUPRC.

Appends to I_injection.csv and I_distance.csv.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MMD"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis import metrics as M  # noqa: E402
from analysis.run_injection import (  # noqa: E402
    N_DRAWS, RNG, monitor_rate, rescore_with_hidden, wilson)

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
N_MON = 500


def apply_extra(df, kind):
    d = df.sort_values(["stay_id", "hr"], kind="stable").copy()
    if kind == "combo_default":
        d["gcs"] = 3.0
        d["urine_output"] = 0.0
    elif kind == "chart_delay":
        d[D.dynamic_columns()] = d.groupby("stay_id")[D.dynamic_columns()].shift(6)
    else:
        raise ValueError(kind)
    return d


def ap_bootstrap(df_a, df_b, B=200, seed=0):
    """paired patient-level bootstrap of AUPRC(b) - AUPRC(a)"""
    from sklearn.metrics import average_precision_score
    a, b = M.eligible(df_a), M.eligible(df_b)
    keys = np.intersect1d(a.subject_id.unique(), b.subject_id.unique())
    ga = {k: v for k, v in a.groupby("subject_id", sort=False)}
    gb = {k: v for k, v in b.groupby("subject_id", sort=False)}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.choice(keys, len(keys), replace=True)
        A = pd.concat([ga[k] for k in pick])
        Bb = pd.concat([gb[k] for k in pick])
        ya, yb = A[D.LAB].to_numpy(int), Bb[D.LAB].to_numpy(int)
        if ya.sum() == 0 or yb.sum() == 0:
            continue
        out.append(average_precision_score(yb, Bb["y_pred"])
                   - average_precision_score(ya, A["y_pred"]))
    d = np.array(out)
    return float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    ids = ctrl.subject_id.unique()
    perm = RNG.permutation(ids)
    R1 = ctrl[ctrl.subject_id.isin(set(perm[: len(perm) // 2]))]
    R2 = ctrl[ctrl.subject_id.isin(set(perm[len(perm) // 2:]))]

    print("scoring R1 ...", flush=True)
    R1s, hR1 = rescore_with_hidden(R1)
    print("scoring R2 baseline ...", flush=True)
    R2s, hR2 = rescore_with_hidden(R2)
    base = M.metrics(R2s)
    print(f"R2 baseline AUROC {base['auroc']:.4f} AUPRC {base['auprc']:.4f}", flush=True)

    rows, drows = [], []
    for kind in ("combo_default", "chart_delay"):
        t1 = time.time()
        d = apply_extra(R2, kind)
        q, h = rescore_with_hidden(d)
        m = M.metrics(q)
        bs = M.paired_bootstrap(R2s, q, B=200)
        apm, aplo, aphi = ap_bootstrap(R2s, q, B=200)
        hits = monitor_rate(R1s, hR1, q, h, RNG)

        rec = {"shift": kind, "kind": kind, "level": 0.0,
               "auroc": m["auroc"], "d_auroc": m["auroc"] - base["auroc"],
               "d_lo": bs["lo"], "d_hi": bs["hi"],
               "auprc": m["auprc"], "auprc_base": base["auprc"],
               "prev": m["prevalence"], "n_b": m["n"],
               "d_auprc": apm, "d_auprc_lo": aplo, "d_auprc_hi": aphi}
        for c in C.CHANNELS:
            k = hits[c]
            rec[f"{c}_detect"] = k / N_DRAWS
            rec[f"{c}_lo"], rec[f"{c}_hi"] = wilson(k, N_DRAWS)
        rows.append(rec)

        acc = {c: [] for c in C.CHANNELS}
        for _ in range(5):
            a = D.sample_stays(R1s, N_MON, RNG)
            b = D.sample_stays(q, N_MON, RNG)
            ch, _ = C.build({"a": a, "b": b}, hidden_frames={"a": hR1, "b": h},
                            want=C.CHANNELS)
            for c in C.CHANNELS:
                acc[c].append(C.mmd(ch["a"][c], ch["b"][c], n_perm=200,
                                    seed=int(RNG.integers(1_000_000))).statistic)
        drows.append({"shift": kind, "kind": kind, "level": 0.0,
                      **{f"{c}_mmd2": float(np.median(acc[c])) for c in C.CHANNELS}})

        print(f"  {kind:16s} dAUROC={rec['d_auroc']:+.4f} "
              f"[{rec['d_lo']:+.3f},{rec['d_hi']:+.3f}]  "
              f"dAUPRC={apm:+.4f} [{aplo:+.3f},{aphi:+.3f}]  "
              f"detect={rec['static_detect']:.2f}/{rec['dynamic_detect']:.2f}/"
              f"{rec['hidden_detect']:.2f}/{rec['output_detect']:.2f}  "
              f"[{time.time()-t1:.0f}s]", flush=True)

    inj = pd.read_csv(os.path.join(OUT, "I_injection.csv"))
    dist = pd.read_csv(os.path.join(OUT, "I_distance.csv"))
    pd.concat([inj, pd.DataFrame(rows)], ignore_index=True).to_csv(
        os.path.join(OUT, "I_injection.csv"), index=False)
    pd.concat([dist, pd.DataFrame(drows)], ignore_index=True).to_csv(
        os.path.join(OUT, "I_distance.csv"), index=False)
    print(f"\nappended 2 rows; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
