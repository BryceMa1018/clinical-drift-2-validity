"""Two follow-ups that the draft needs and that do not depend on any new modelling.

3. Temporal alignment, replicated.  The single-draw result flipped between the GBDT pilot
   and the TCN, so it needs a distribution rather than one number.  Harm is computed once
   on the full era frames (it does not depend on the draw); the band distances are
   recomputed on 20 independent 800-vs-800 draws.

4. Output-channel size calibration at 500 true-null splits (the 100-split estimate was
   0.11, above nominal).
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

from mmd_ts import localize_windows  # noqa: E402

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis import metrics as M  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
EDGES = [0.0, 6.0, 12.0, 18.0, 24.0]
REF = "control"


def alignment(reps=20):
    df = D.load_hourly()
    fr = D.split_roles(df)
    # harm is fixed: computed on the full frames
    harm = []
    for s, e in zip(EDGES[:-1], EDGES[1:]):
        a = M.band_metrics(fr[REF], s, e)
        b = M.band_metrics(fr["test1"], s, e)
        harm.append({"band": f"{s:g}-{e:g}h", "d_auroc": b["auroc"] - a["auroc"],
                     "auroc_ref": a["auroc"], "auroc_tgt": b["auroc"]})
    harm = pd.DataFrame(harm)

    rng = np.random.default_rng(2025)
    rows = []
    for rep in range(reps):
        a = D.sample_stays(fr[REF], 800, rng)
        b = D.sample_stays(fr["test1"], 800, rng)
        ch, _ = C.build({REF: a, "t": b}, want=("dynamic",))
        t = C.tester(seed=rep)
        w = localize_windows(t, ch[REF]["dynamic"], ch["t"]["dynamic"], edges=EDGES)
        rec = {"rep": rep}
        for i, (s, e) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            rec[f"mmd2_{s:g}_{e:g}"] = w.statistic[i]
            rec[f"padj_{s:g}_{e:g}"] = w.p_adjusted[i]
        rows.append(rec)
        if (rep + 1) % 5 == 0:
            print(f"   alignment {rep+1}/{reps}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "J_alignment_raw.csv"), index=False)

    bands = [f"{s:g}_{e:g}" for s, e in zip(EDGES[:-1], EDGES[1:])]
    summ = []
    for i, key in enumerate(bands):
        col = f"mmd2_{key}"
        summ.append({"band": harm.loc[i, "band"],
                     "mmd2_median": float(d[col].median()),
                     "mmd2_lo": float(d[col].quantile(0.025)),
                     "mmd2_hi": float(d[col].quantile(0.975)),
                     "d_auroc": float(harm.loc[i, "d_auroc"])})
    summ = pd.DataFrame(summ)
    summ["argmax_share"] = [
        float((d[[f"mmd2_{k}" for k in bands]].to_numpy().argmax(axis=1) == i).mean())
        for i in range(len(bands))]
    summ.to_csv(os.path.join(OUT, "J_alignment.csv"), index=False)
    print(summ.round(4).to_string(index=False))
    return summ


def size_output(reps=500):
    df = D.load_hourly()
    fr = D.split_roles(df)
    pool = D.sample_stays(fr[REF], 1200, np.random.default_rng(7))
    ids = pool.subject_id.unique()
    rng = np.random.default_rng(303)
    ps = []
    for rep in range(reps):
        perm = rng.permutation(ids)
        a = pool[pool.subject_id.isin(set(perm[: len(perm) // 2]))]
        b = pool[pool.subject_id.isin(set(perm[len(perm) // 2:]))]
        ch, _ = C.build({"a": a, "b": b}, want=("output",))
        ps.append(C.mmd(ch["a"]["output"], ch["b"]["output"], n_perm=200).p_value)
        if (rep + 1) % 100 == 0:
            print(f"   size {rep+1}/{reps}  running rate {np.mean(np.array(ps) <= 0.05):.3f}",
                  flush=True)
    s = pd.Series(ps, name="p_output")
    s.to_csv(os.path.join(OUT, "J_size_output.csv"), index=False)
    k = int((s <= 0.05).sum())
    n = len(s)
    from statsmodels.stats.proportion import proportion_confint  # optional

    lo, hi = proportion_confint(k, n, method="wilson")
    print(f"output size at 0.05: {k}/{n} = {k/n:.3f}  Wilson [{lo:.3f}, {hi:.3f}]")
    pd.DataFrame([{"channel": "output", "reps": n, "k": k, "rate": k / n,
                   "wilson_lo": lo, "wilson_hi": hi}]).to_csv(
        os.path.join(OUT, "J_size_output_summary.csv"), index=False)


def main():
    t0 = time.time()
    print("=== J3. temporal alignment, replicated ===", flush=True)
    alignment()
    print(f"[{time.time()-t0:.0f}s]\n")
    print("=== J4. output-channel size calibration, 500 splits ===", flush=True)
    size_output()
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
