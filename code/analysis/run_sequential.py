"""Sequential monitoring: CUSUM on batch-level monitor statistics.

MIMIC dates are shifted per subject, so there is no usable within-era chronology. The
change point is therefore constructed: a stream of monitoring batches is drawn from the
control era up to a known batch and from a different population afterwards.

Block membership is encoded in the id itself (each block gets a disjoint offset), because
the preprocessing sorts admissions by stay_id and any positional split would be wrong.

Outputs analysis/out/K_sequential.csv.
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

from mmd_ts.kernels import l2_kernel  # noqa: E402

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(808)

OFF1 = 10 ** 12
OFF2 = 2 * 10 ** 12
N_BATCH = 100
N_PRE = 7
N_POST = 7
N_CAL = 300
N_REP = 300
CH = ("static", "dynamic", "output")
K_ALLOW = 0.5


def tag(df, off):
    d = df.copy()
    d["stay_id"] = d["stay_id"].astype("int64") + off
    d["subject_id"] = d["subject_id"].astype("int64") + off
    return d


def gram(P):
    single = all(len(t) == 1 for t, _ in P.patients)
    K, _ = l2_kernel(P, window=C.WINDOW, coverage_power=0.0 if single else 4.0)
    return K


def mmd2_block(K, ia, ib):
    A = K[np.ix_(ia, ia)].copy()
    B = K[np.ix_(ib, ib)].copy()
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(B, 0.0)
    return (A.sum() / (n1 * (n1 - 1.0)) + B.sum() / (n2 * (n2 - 1.0))
            - 2.0 * AB.sum() / (n1 * n2))


def batch(K, ia, pool):
    idx = RNG.choice(pool, size=N_BATCH, replace=False)
    return mmd2_block(K, ia, idx)


def run_cusum(ts, mu, sd, h):
    s = 0.0
    for t, v in enumerate(ts):
        s = max(0.0, s + (v - mu) / sd - K_ALLOW)
        if s > h:
            return t
    return None


def analyse(name, K, ia, ic, ish):
    cal = np.array([[batch(K, ia, ic) for _ in range(N_PRE + N_POST)]
                    for _ in range(N_CAL)])
    mu, sd = float(cal.mean()), float(cal.std() + 1e-12)
    z = (cal - mu) / sd
    acc = np.zeros(z.shape[0])
    cs = np.zeros_like(z)
    for t in range(z.shape[1]):
        acc = np.maximum(0.0, acc + z[:, t] - K_ALLOW)
        cs[:, t] = acc
    h = float(np.quantile(cs.max(axis=1), 0.95))

    fa = sum(run_cusum([batch(K, ia, ic) for _ in range(N_PRE + N_POST)],
                       mu, sd, h) is not None for _ in range(N_REP))
    delays = []
    for _ in range(N_REP):
        ts = [batch(K, ia, ic) for _ in range(N_PRE)]
        ts += [batch(K, ia, ish) for _ in range(N_POST)]
        t = run_cusum(ts, mu, sd, h)
        delays.append(np.nan if t is None else max(1, t - N_PRE + 1))
    dl = np.array(delays, float)
    ok = ~np.isnan(dl)
    return {"channel": name, "h": h, "false_alarm_rate": fa / N_REP,
            "detect_rate": float(ok.mean()),
            "delay_median": float(np.nanmedian(dl)) if ok.any() else np.nan,
            "delay_p90": float(np.nanquantile(dl, 0.9)) if ok.any() else np.nan}


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    test1 = df[df.role == "test1"].copy()

    subj = ctrl.subject_id.unique().copy()
    RNG.shuffle(subj)
    ref = ctrl[ctrl.subject_id.isin(set(subj[:200]))]
    cstream = ctrl[ctrl.subject_id.isin(set(subj[200:600]))]
    null_stream = ctrl[ctrl.subject_id.isin(set(subj[600:1000]))]

    t1_subj = test1.subject_id.unique().copy()
    RNG.shuffle(t1_subj)
    tstream = test1[test1.subject_id.isin(set(t1_subj[:400]))]

    print(f"ref {ref.stay_id.nunique()} | ctrl stream {cstream.stay_id.nunique()} | "
          f"null {null_stream.stay_id.nunique()} | 2017-19 {tstream.stay_id.nunique()}",
          flush=True)

    rows = []
    for tag_, shifted in (("control_to_control", null_stream),
                          ("control_to_2017_19", tstream)):
        t1 = time.time()
        pooled = pd.concat([tag(ref, 0), tag(cstream, OFF1), tag(shifted, OFF2)],
                           ignore_index=True)
        ch, _ = C.build({"all": pooled}, want=CH)
        for name in CH:
            P = ch["all"][name]
            K = gram(P)
            adm = np.asarray(P.admissions, dtype=np.int64)
            ia = np.flatnonzero(adm < OFF1)
            ic = np.flatnonzero((adm >= OFF1) & (adm < OFF2))
            ish = np.flatnonzero(adm >= OFF2)
            rec = {"stream": tag_, **analyse(name, K, ia, ic, ish)}
            rows.append(rec)
            print(f"  {tag_:20s} {name:8s} h={rec['h']:5.2f} "
                  f"FAR={rec['false_alarm_rate']:.3f} detect={rec['detect_rate']:.2f} "
                  f"delay_med={rec['delay_median']:.1f} p90={rec['delay_p90']:.1f} "
                  f"[{time.time()-t1:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "K_sequential.csv"), index=False)
    print("\n" + res.round(3).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
