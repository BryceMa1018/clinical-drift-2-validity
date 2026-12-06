"""Sample-size sensitivity: detection rate against the number of admissions monitored.

Blocks are identified by id offsets (the preprocessing sorts by stay_id, so positional
splits would be wrong).  The Gram matrix is built once per shift; each draw only slices
it and permutes labels.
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

from mmd_ts.test import mmd2_from_gram  # noqa: E402

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis.run_injection import apply_shift, rescore_with_hidden  # noqa: E402
from analysis.run_sequential import OFF1, OFF2, gram, tag  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(515)
SIZES = (100, 200, 300, 500)
N_DRAW = 20
N_PERM = 200
CH = ("static", "dynamic", "output")
SHIFTS = [("none", 0.0), ("gcs_default", 0.5), ("temp_fahrenheit", 0.0), ("noise", 0.35)]


def detection(K, ic, ish, n, rng):
    a = rng.choice(ic, size=n, replace=False)
    b = rng.choice(ish, size=n, replace=False)
    idx = np.concatenate([a, b])
    sub = K[np.ix_(idx, idx)]
    Z = np.zeros((N_PERM + 1, len(idx)), dtype=bool)
    Z[0, :n] = True
    for i in range(1, N_PERM + 1):
        z = Z[0].copy()
        rng.shuffle(z)
        Z[i] = z
    st = mmd2_from_gram(sub, Z)
    return (1.0 + np.sum(st[1:] >= st[0])) / (N_PERM + 1.0)


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    RNG.shuffle(subj)
    ref = ctrl[ctrl.subject_id.isin(set(subj[:200]))]
    base = ctrl[ctrl.subject_id.isin(set(subj[200:700]))]
    null_pool = ctrl[ctrl.subject_id.isin(set(subj[700:1200]))]

    rows = []
    for kind, level in SHIFTS:
        tag_ = kind if level == 0 else f"{kind}_{int(round(level * 100)):02d}"
        if kind == "none":
            shifted = null_pool
        else:
            d = apply_shift(base, kind, level, RNG)
            shifted, _ = rescore_with_hidden(d)
        pooled = pd.concat([tag(ref, 0), tag(base, OFF1), tag(shifted, OFF2)],
                           ignore_index=True)
        ch, _ = C.build({"all": pooled}, want=CH)
        for name in CH:
            P = ch["all"][name]
            K = gram(P)
            adm = np.asarray(P.admissions, dtype=np.int64)
            ic = np.flatnonzero((adm >= OFF1) & (adm < OFF2))
            ish = np.flatnonzero(adm >= OFF2)
            for n in SIZES:
                hits = [detection(K, ic, ish, n, RNG) <= 0.05 for _ in range(N_DRAW)]
                rows.append({"shift": tag_, "channel": name, "n": n,
                             "detect": float(np.mean(hits))})
            print(f"  {tag_:18s} {name:8s} " +
                  " ".join(f"n={r['n']}:{r['detect']:.2f}" for r in rows
                           if r["shift"] == tag_ and r["channel"] == name)
                  + f"  [{time.time()-t0:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "L_samplesize.csv"), index=False)
    print("\n" + res.pivot_table(index=["shift", "n"], columns="channel",
                                 values="detect").round(2).to_string())


if __name__ == "__main__":
    main()
