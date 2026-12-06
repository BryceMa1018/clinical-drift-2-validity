"""Controlled injections with replication.

Design
    The control era is split by subject into R1 and R2.
    monitor : MMD(R1_sample, perturb(R2)_sample)      disjoint patients, exact permutation
    harm    : AUROC(R2) vs AUROC(perturb(R2))         paired on the whole R2

    Each shift is re-scored once on the full R2 (so the AUROC interval is as tight as the
    cohort allows), then the monitor is evaluated on 20 independent 500-vs-500 draws to
    get a detection rate with a Wilson interval.

Shift families
    gcs_default   a fraction of admissions have GCS charted as the default 3
                  (sedation / charting artefact).  This is the graded damage ladder.
    noise, temp_fahrenheit, labs_all_missing, temporal_jitter, label_prior
                  the benign and structural contrasts.

Writes analysis/out/I_injection.csv.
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
from analysis import scoring as S  # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

RNG = np.random.default_rng(99)
N_PERM = 400
N_DRAWS = 20
N_MON = 500
VITALS = ["sbp", "dbp", "map", "heart_rate", "respiratory_rate", "spo2", "temperature"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def apply_shift(df, kind, level, rng):
    d = df.copy()
    if kind == "none":
        return d
    if kind == "gcs_default":
        ids = d.stay_id.unique()
        pick = rng.choice(ids, size=int(round(level * len(ids))), replace=False)
        d.loc[d.stay_id.isin(set(pick)), "gcs"] = 3.0
    elif kind == "noise":
        for c in VITALS:
            d[c] = d[c] * (1.0 + level * rng.standard_normal(len(d)))
    elif kind == "temp_fahrenheit":
        d["temperature"] = d["temperature"] * 9.0 / 5.0 + 32.0
    elif kind == "labs_all_missing":
        for c in D.dynamic_columns():
            if c not in VITALS:
                d[c] = np.nan
    elif kind == "temporal_jitter":
        d["hr"] = d["hr"] + 3
    elif kind == "label_prior":
        pos = d.loc[d.evaluation_eligible & (d.y_true == 1), "stay_id"].unique()
        keep = set(d.stay_id.unique()) - set(rng.choice(pos, int(0.5 * len(pos)),
                                                       replace=False))
        d = d[d.stay_id.isin(keep)]
    else:
        raise ValueError(kind)
    return d


def rescore_with_hidden(d):
    res, hid = S.rescore(d, want_hidden=True)
    q = d.merge(res, on=["subject_id", "hadm_id", "stay_id", "hr"], how="left",
                suffixes=("", "_new"))
    q["y_pred"] = q["y_pred_new"]
    q = q.drop(columns=[c for c in ("y_pred_new", "raw_logit_new") if c in q])
    cols = [f"h{j}" for j in range(hid.shape[1])]
    h = pd.concat([res[["subject_id", "hadm_id", "stay_id", "hr"]],
                   pd.DataFrame(hid, columns=cols)], axis=1)
    return q, h


def monitor_rate(r1, hr1, r2, hr2, rng, draws=N_DRAWS, n=N_MON):
    """detection rate per channel over independent subsamples"""
    hits = {c: 0 for c in C.CHANNELS}
    for _ in range(draws):
        a = D.sample_stays(r1, n, rng)
        b = D.sample_stays(r2, n, rng)
        ch, _ = C.build({"a": a, "b": b},
                        hidden_frames={"a": hr1, "b": hr2},
                        want=C.CHANNELS)
        for c in C.CHANNELS:
            r = C.mmd(ch["a"][c], ch["b"][c], n_perm=N_PERM,
                      seed=int(rng.integers(1_000_000)))
            hits[c] += r.p_value <= 0.05
    return hits


def main():
    t0 = time.time()
    print("loading ...", flush=True)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    ids = ctrl.subject_id.unique()
    perm = RNG.permutation(ids)
    R1 = ctrl[ctrl.subject_id.isin(set(perm[: len(perm) // 2]))]
    R2 = ctrl[ctrl.subject_id.isin(set(perm[len(perm) // 2:]))]
    print(f"R1 {R1.stay_id.nunique()} stays | R2 {R2.stay_id.nunique()} stays", flush=True)

    print("scoring R1 ...", flush=True)
    R1s, hR1 = rescore_with_hidden(R1)
    print("scoring R2 baseline ...", flush=True)
    R2s, hR2 = rescore_with_hidden(R2)
    base = M.metrics(R2s)
    print(f"R2 baseline AUROC {base['auroc']:.4f} n={base['n']} pos={base['positives']} "
          f"[{time.time()-t0:.0f}s]\n", flush=True)

    plan = [("none", 0.0), ("gcs_default", 0.25), ("gcs_default", 0.50),
            ("gcs_default", 0.75), ("gcs_default", 1.00),
            ("noise", 0.10), ("noise", 0.35),
            ("temp_fahrenheit", 0.0), ("labs_all_missing", 0.0),
            ("temporal_jitter", 0.0), ("label_prior", 0.0)]

    rows = []
    for kind, level in plan:
        t1 = time.time()
        tag = kind if level == 0 else f"{kind}_{int(round(level * 100)):02d}"
        if kind == "temporal_jitter":
            q = R2s.copy(); q["hr"] = q["hr"] + 3
            h = hR2.copy(); h["hr"] = h["hr"] + 3
        elif kind == "label_prior":
            d = apply_shift(R2, kind, level, RNG)
            keep = set(d.stay_id.unique())
            q = R2s[R2s.stay_id.isin(keep)].copy()
            h = hR2[hR2.stay_id.isin(keep)].copy()
        elif kind == "none":
            q, h = R2s, hR2
        else:
            d = apply_shift(R2, kind, level, RNG)
            q, h = rescore_with_hidden(d)

        m = M.metrics(q)
        bs = M.paired_bootstrap(R2s, q, B=200)
        hits = monitor_rate(R1s, hR1, q, h, RNG)

        rec = {"shift": tag, "kind": kind, "level": level,
               "auroc": m["auroc"], "d_auroc": m["auroc"] - base["auroc"],
               "d_lo": bs["lo"], "d_hi": bs["hi"],
               "auprc": m["auprc"], "auprc_base": base["auprc"],
               "prev": m["prevalence"], "n_b": m["n"]}
        for c in C.CHANNELS:
            k = hits[c]
            rec[f"{c}_detect"] = k / N_DRAWS
            rec[f"{c}_lo"], rec[f"{c}_hi"] = wilson(k, N_DRAWS)
        rows.append(rec)
        print(f"  {tag:20s} dAUROC={rec['d_auroc']:+.4f} "
              f"[{rec['d_lo']:+.3f},{rec['d_hi']:+.3f}]  "
              f"detect st/dy/hid/out = "
              f"{rec['static_detect']:.2f}/{rec['dynamic_detect']:.2f}/"
              f"{rec['hidden_detect']:.2f}/{rec['output_detect']:.2f}  "
              f"[{time.time()-t1:.0f}s / {time.time()-t0:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "I_injection.csv"), index=False)
    print("\n" + res.drop(columns=["kind", "level"]).round(4).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
