"""Does the quadratic feature map see anything the linear map misses?

The companion simulation found that a quadratic map is the only one that detects a pure
dependence change (our 'physiological decoupling' scenario).  That arm was never run on the
real cohort, because 52 channels give 1,378 cross-products per grid point.  Here we reduce
to 12 principal components of the dynamic channel -- fit on the control era, label-blind --
and compare the three admissible feature maps on four shifts.

Outputs analysis/out/M_quadratic.csv.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MMD"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis.run_injection import apply_shift, rescore_with_hidden  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(606)
K = 12
N = 600
DRAWS = 8
MAPS = ("linear", "quadratic", "both")


def project(df, med, pca, scaler):
    dfp, _ = D.prepare(df, D.dynamic_columns(), med)
    X = scaler.transform(dfp[D.dynamic_columns()].to_numpy(np.float32))
    X = pca.transform(X)
    out = dfp[["subject_id", "hadm_id", "stay_id", "hr"]].copy()
    for j in range(K):
        out[f"pc{j}"] = X[:, j]
    return out


def offset(df, off):
    d = df.copy()
    d["stay_id"] = d["stay_id"].astype("int64") + off
    d["subject_id"] = d["subject_id"].astype("int64") + off
    return d


def cohort(df, subj):
    cols = [f"pc{j}" for j in range(K)]
    seqs = D.sequences(df, cols, window=24.0)
    return D.patients(seqs, subj, cols)


def main():
    t0 = time.time()
    full = D.load_hourly()
    ctrl, test1 = full[full.role == "control"], full[full.role == "test1"]

    ctrl_p, med = D.prepare(ctrl, D.dynamic_columns())
    Xc = ctrl_p[D.dynamic_columns()].to_numpy(np.float32)
    scaler = StandardScaler().fit(Xc)
    pca = PCA(n_components=K, random_state=0).fit(scaler.transform(Xc))
    var = float(pca.explained_variance_ratio_.sum())
    print(f"12 components explain {var:.3f} of the standardised dynamic variance", flush=True)

    subj = ctrl.subject_id.unique().copy()
    RNG.shuffle(subj)
    base = ctrl[ctrl.subject_id.isin(set(subj[300:1000]))]
    null = ctrl[ctrl.subject_id.isin(set(subj[1000:1700]))]

    t1_subj = test1.subject_id.unique().copy()
    RNG.shuffle(t1_subj)
    tstream = test1[test1.subject_id.isin(set(t1_subj[:700]))]

    g = offset(rescore_with_hidden(apply_shift(base, "gcs_default", 0.5, RNG))[0], 10 ** 12)
    nz = offset(rescore_with_hidden(apply_shift(base, "noise", 0.35, RNG))[0], 2 * 10 ** 12)

    pairs = [("natural_2017_19", project(base, med, pca, scaler),
              project(tstream, med, pca, scaler)),
             ("gcs_default_50", project(base, med, pca, scaler),
              project(g, med, pca, scaler)),
             ("noise_35", project(base, med, pca, scaler),
              project(nz, med, pca, scaler)),
             ("null", project(base, med, pca, scaler),
              project(null, med, pca, scaler))]

    rows = []
    for tag, fa, fb in pairs:
        sa, sb = D.subject_map(fa), D.subject_map(fb)
        for mp in MAPS:
            stats, hits = [], 0
            for _ in range(DRAWS):
                a = D.sample_stays(fa, N, RNG)
                b = D.sample_stays(fb, N, RNG)
                pa = cohort(a, sa)
                pb = cohort(b, sb)
                r = C.mmd(pa, pb, n_perm=200, feature_map=mp)
                stats.append(r.statistic)
                hits += r.p_value <= 0.05
            rows.append({"shift": tag, "feature_map": mp,
                         "mmd2": float(np.median(stats)), "detect": hits / DRAWS})
            print(f"  {tag:18s} {mp:10s} MMD2={np.median(stats):.6f} "
                  f"detect={hits/DRAWS:.2f}  [{time.time()-t0:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "M_quadratic.csv"), index=False)
    print("\n" + res.pivot_table(index="shift", columns="feature_map",
                                 values=["mmd2", "detect"]).round(5).to_string())


if __name__ == "__main__":
    main()
