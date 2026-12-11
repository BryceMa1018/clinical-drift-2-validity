"""The GCS charting ladder at ten levels, for the within-family analysis.

The main injection run places four points on this family (25, 50, 75 and 100 per cent of
admissions charted as GCS 3). Four points are enough to see that distance and harm rise
together but not enough to estimate the rank correlation with any precision, so this script
re-runs the ladder at ten levels using the same protocol:

    monitor : MMD(R1 sample, perturb(R2) sample), disjoint patients
    harm    : AUROC(R2) versus AUROC(perturb(R2)), paired bootstrap on the whole of R2

Only the statistic is needed here, not a p-value, so the permutation count is zero and the
script is about an order of magnitude faster than the full injection run.

Writes ``out/family_ladder.csv``.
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
import run_injection as I  # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

LEVELS = [round(x, 2) for x in np.arange(0.10, 1.01, 0.10)]
N_REPEAT = 5
SEED = 4242


def channel_distances(R1s, hR1, q, h, rng):
    """median over repeated independent draws, as in run_injection.py"""
    acc = {c: [] for c in C.CHANNELS}
    for _ in range(N_REPEAT):
        a = D.sample_stays(R1s, I.N_MON, rng)
        b = D.sample_stays(q, I.N_MON, rng)
        ch, _ = C.build({"a": a, "b": b}, hidden_frames={"a": hR1, "b": h},
                        want=C.CHANNELS)
        for c in C.CHANNELS:
            r = C.mmd(ch["a"][c], ch["b"][c], n_perm=0, seed=0)
            acc[c].append(r.statistic)
    return {f"{c}_mmd2": float(np.median(acc[c])) for c in C.CHANNELS}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    print("loading ...", flush=True)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    ids = ctrl.subject_id.unique()
    perm = rng.permutation(ids)
    R1 = ctrl[ctrl.subject_id.isin(set(perm[: len(perm) // 2]))]
    R2 = ctrl[ctrl.subject_id.isin(set(perm[len(perm) // 2:]))]
    print(f"R1 {R1.stay_id.nunique()} stays | R2 {R2.stay_id.nunique()} stays", flush=True)

    R1s, hR1 = I.rescore_with_hidden(R1)
    R2s, hR2 = I.rescore_with_hidden(R2)
    base = M.metrics(R2s)
    print(f"baseline AUROC {base['auroc']:.4f}", flush=True)

    rows = []
    for level in LEVELS:
        t1 = time.time()
        d = I.apply_shift(R2, "gcs_default", level, rng)
        q, h = I.rescore_with_hidden(d)
        m = M.metrics(q)
        bs = M.paired_bootstrap(R2s, q, B=200)
        rec = {"level": level, "auroc": m["auroc"],
               "d_auroc": m["auroc"] - base["auroc"],
               "d_lo": bs["lo"], "d_hi": bs["hi"]}
        rec.update(channel_distances(R1s, hR1, q, h, rng))
        rows.append(rec)
        print(f"  GCS {level:.0%}  dAUROC={rec['d_auroc']:+.4f} "
              f"[{rec['d_lo']:+.3f},{rec['d_hi']:+.3f}]  "
              f"dyn={rec['dynamic_mmd2']:.4f} out={rec['output_mmd2']:.4f} "
              f"[{time.time()-t1:.0f}s / {time.time()-t0:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "family_ladder.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
