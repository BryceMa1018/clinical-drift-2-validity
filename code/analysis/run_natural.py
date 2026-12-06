"""Natural-drift analysis across the temporal_pre6 delivery.

Sections
    A  cohort and performance table (full data, matches the official model_metrics)
    B  monitor distance per channel per target era (replicated sampling)
    C  localisation: which variables, which part of the stay
    D  temporal alignment: does the distance peak where the harm peaks?
    E  inference unit: patient vs admission vs naive patient-hour
    F  size calibration on a true null
    G  prevalence decomposition of the AUPRC change
    H  robustness to window / coverage weight

Writes analysis/out/*.csv and analysis/figures/*.svg.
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

from mmd_ts import DriftTester, from_arrays, localize_variables, localize_windows  # noqa: E402

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis import metrics as M  # noqa: E402

OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figures")
CACHE = os.path.join(OUT, "hidden_cache")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

N_POOL = 1200
N_PERM = 400
N_REPS = 8
EDGES = [0.0, 6.0, 12.0, 18.0, 24.0]
REF = "control"


# ---------------------------------------------------------------- hidden cache
def hidden_cached(role, df):
    path = os.path.join(CACHE, f"hidden_{role}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    t0 = time.time()
    h = C.hidden_table(df)
    h.to_parquet(path, index=False)
    print(f"   hidden[{role}] {len(h)} rows in {time.time()-t0:.0f}s")
    return h


# ---------------------------------------------------------------- A
def section_A(frames):
    rows = []
    for r in D.ROLES:
        m = M.metrics(frames[r])
        m["role"] = r
        m["era"] = D.ROLE_LABEL[r]
        m["stays"] = int(frames[r].stay_id.nunique())
        m["hours"] = int(len(frames[r]))
        rows.append(m)
    t = pd.DataFrame(rows)[["role", "era", "stays", "hours", "n", "positives",
                            "prevalence", "auroc", "auprc", "lift", "mean_pred"]]
    t.to_csv(os.path.join(OUT, "A_cohort.csv"), index=False)
    print(t.round(4).to_string(index=False))
    return t


# ---------------------------------------------------------------- B
def section_B(pool, rng):
    rows = []
    for tgt in ("test1", "test2"):
        for rep in range(N_REPS):
            a = D.sample_stays(pool[REF], 800, rng)
            b = D.sample_stays(pool[tgt], 800, rng)
            hid = {REF: pool_hidden[REF], tgt: pool_hidden[tgt]}
            ch, _ = C.build({REF: a, tgt: b}, hidden_frames=hid,
                            want=("static", "dynamic", "hidden", "output"))
            rec = {"target": tgt, "rep": rep}
            for name in C.CHANNELS:
                r = C.mmd(ch[REF][name], ch[tgt][name])
                rec[f"{name}_mmd2"] = r.statistic
                rec[f"{name}_p"] = r.p_value
            rows.append(rec)
        print(f"   B {tgt} done [{time.time()-T0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "B_channels_raw.csv"), index=False)
    agg = []
    for tgt, g in df.groupby("target"):
        rec = {"target": tgt}
        for name in C.CHANNELS:
            rec[f"{name}_mmd2"] = float(np.median(g[f"{name}_mmd2"]))
            rec[f"{name}_detect"] = float((g[f"{name}_p"] <= 0.05).mean())
            rec[f"{name}_p_median"] = float(np.median(g[f"{name}_p"]))
        agg.append(rec)
    agg = pd.DataFrame(agg)
    agg.to_csv(os.path.join(OUT, "B_channels.csv"), index=False)
    print(agg.round(4).to_string(index=False))
    return df, agg


# ---------------------------------------------------------------- C
def section_C(pool, rng):
    a = D.sample_stays(pool[REF], 800, rng)
    b = D.sample_stays(pool["test1"], 800, rng)
    ch, _ = C.build({REF: a, "test1": b}, want=("dynamic",))
    tester = C.tester(seed=7)
    vdf = localize_variables(tester, ch[REF]["dynamic"], ch["test1"]["dynamic"])
    vdf.to_csv(os.path.join(OUT, "C_variables.csv"), index=False)
    import json; json.dump({"p_global": float(vdf.attrs["p_global"]), "n_perm": int(N_PERM)}, open(os.path.join(OUT, "C_meta.json"), "w"))
    wdf = localize_windows(tester, ch[REF]["dynamic"], ch["test1"]["dynamic"], edges=EDGES)
    wdf.to_csv(os.path.join(OUT, "C_windows.csv"), index=False)
    print("   top variables:")
    print(vdf.head(10).round(5).to_string(index=False))
    print(f"   family-wise global p = {vdf.attrs['p_global']:.4f}")
    print(wdf.round(5).to_string(index=False))
    return vdf, wdf


# ---------------------------------------------------------------- D
def section_D(frames, pool, rng):
    a = D.sample_stays(pool[REF], 800, rng)
    b = D.sample_stays(pool["test1"], 800, rng)
    ch, _ = C.build({REF: a, "test1": b}, want=("dynamic", "output"))
    rows = []
    for name in ("dynamic", "output"):
        t = C.tester(seed=7)
        w = localize_windows(t, ch[REF][name], ch["test1"][name], edges=EDGES)
        for i, (s, e) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            rows.append({"channel": name, "band": f"{s:g}-{e:g}h",
                         "t_start": s, "t_end": e, "mmd2": w.statistic[i],
                         "p_adj": w.p_adjusted[i]})
    dist = pd.DataFrame(rows)

    harm = []
    for s, e in zip(EDGES[:-1], EDGES[1:]):
        ma = M.band_metrics(frames[REF], s, e)
        mb = M.band_metrics(frames["test1"], s, e)
        harm.append({"band": f"{s:g}-{e:g}h", "t_start": s, "t_end": e,
                     "auroc_ref": ma["auroc"], "auroc_tgt": mb["auroc"],
                     "d_auroc": mb["auroc"] - ma["auroc"],
                     "prev_ref": ma["prevalence"], "prev_tgt": mb["prevalence"]})
    harm = pd.DataFrame(harm)
    out = harm.copy()
    for name in ("dynamic", "output"):
        out = out.merge(dist[dist.channel == name][["band", "mmd2", "p_adj"]]
                        .rename(columns={"mmd2": f"{name}_mmd2",
                                         "p_adj": f"{name}_p_adj"}), on="band")
    out.to_csv(os.path.join(OUT, "D_alignment.csv"), index=False)
    print(out.round(4).to_string(index=False))
    i_d = int(np.argmax(out.dynamic_mmd2))
    i_h = int(np.argmax(np.abs(out.d_auroc)))
    print(f"   distance peak {out.band[i_d]}  |  harm peak {out.band[i_h]}  "
          f"aligned={i_d == i_h}")
    return out


# ---------------------------------------------------------------- E
def section_E(pool, rng, reps=40):
    ids = pool[REF].subject_id.unique()
    res = []
    for rep in range(reps):
        perm = rng.permutation(ids)
        half = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])
        a = pool[REF][pool[REF].subject_id.isin(half[0])]
        b = pool[REF][pool[REF].subject_id.isin(half[1])]
        ch, _ = C.build({REF: a, "x": b}, want=("dynamic",))

        pa = ch[REF]["dynamic"]; pb = ch["x"]["dynamic"]
        p_patient = C.mmd(pa, pb, n_perm=200).p_value

        pa2 = D.patients({k: v for k, v in zip(pa.admissions, pa.patients)},
                         D.subject_map(a), D.dynamic_columns())
        pb2 = D.patients({k: v for k, v in zip(pb.admissions, pb.patients)},
                         D.subject_map(b), D.dynamic_columns())
        pa2.entities = np.array(list(pa.admissions), dtype=object)
        pb2.entities = np.array(list(pb.admissions), dtype=object)
        p_adm = C.mmd(pa2, pb2, n_perm=200).p_value

        ea_df, med = D.prepare(a, D.dynamic_columns())
        eb_df, _ = D.prepare(b, D.dynamic_columns(), med)
        ea = M.eligible(ea_df).sample(min(3000, len(M.eligible(ea_df))), random_state=rep)
        eb = M.eligible(eb_df).sample(min(3000, len(M.eligible(eb_df))), random_state=rep + 99)
        ha = from_arrays([(np.array([0.0]), r.reshape(1, -1))
                          for r in ea[D.dynamic_columns()].to_numpy(np.float32)],
                         D.dynamic_columns(), min_len=1)
        hb = from_arrays([(np.array([0.0]), r.reshape(1, -1))
                          for r in eb[D.dynamic_columns()].to_numpy(np.float32)],
                         D.dynamic_columns(), min_len=1)
        ha.entities = np.arange(len(ha)); hb.entities = np.arange(len(hb)) + 10 ** 7
        p_hour = C.mmd(ha, hb, n_perm=200).p_value
        res.append({"rep": rep, "patient": p_patient, "admission": p_adm, "hour": p_hour})
        if (rep + 1) % 10 == 0:
            print(f"   E {rep+1}/{reps} [{time.time()-T0:.0f}s]", flush=True)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "E_inference_unit.csv"), index=False)
    print("   rejection rate at 0.05: " +
          "  ".join(f"{c}={np.mean(df[c] <= 0.05):.2f}" for c in ("patient", "admission", "hour")))
    return df


# ---------------------------------------------------------------- F
def section_F(pool, rng, reps=100):
    ids = pool[REF].subject_id.unique()
    res = []
    for rep in range(reps):
        perm = rng.permutation(ids)
        a = pool[REF][pool[REF].subject_id.isin(set(perm[: len(perm) // 2]))]
        b = pool[REF][pool[REF].subject_id.isin(set(perm[len(perm) // 2:]))]
        ch, _ = C.build({REF: a, "x": b}, want=("static", "dynamic", "output"))
        rec = {"rep": rep}
        for name in ("static", "dynamic", "output"):
            rec[name] = C.mmd(ch[REF][name], ch["x"][name], n_perm=200).p_value
        res.append(rec)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "F_size.csv"), index=False)
    print("   size at 0.05: " + "  ".join(
        f"{c}={np.mean(df[c] <= 0.05):.2f}" for c in ("static", "dynamic", "output")))
    return df


# ---------------------------------------------------------------- G
def section_G(frames):
    rows = []
    for r in ("test1", "test2"):
        ma, mb = M.metrics(frames[REF]), M.metrics(frames[r])
        dec = M.prevalence_decomposition(ma["prevalence"], ma["auprc"],
                                         mb["prevalence"], mb["auprc"])
        rows.append({"target": r, "auprc_ref": ma["auprc"], "auprc_tgt": mb["auprc"],
                     "prev_ref": ma["prevalence"], "prev_tgt": mb["prevalence"],
                     "lift_ref": ma["lift"], "lift_tgt": mb["lift"],
                     "auroc_ref": ma["auroc"], "auroc_tgt": mb["auroc"],
                     **dec})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "G_prevalence.csv"), index=False)
    print(df.round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------- H
def section_H(pool, rng):
    a = D.sample_stays(pool[REF], 600, rng)
    b = D.sample_stays(pool["test1"], 600, rng)
    rows = []
    for w in (12.0, 24.0, 48.0):
        ch, _ = C.build({REF: a, "x": b}, want=("dynamic",), window=w)
        rows.append({"config": f"window={w:g}", "mmd2":
                     C.mmd(ch[REF]["dynamic"], ch["x"]["dynamic"], window=w).statistic})
    for cp in (0.0, 2.0, 4.0):
        ch, _ = C.build({REF: a, "x": b}, want=("dynamic",))
        rows.append({"config": f"coverage^{cp:g}", "mmd2":
                     C.mmd(ch[REF]["dynamic"], ch["x"]["dynamic"],
                           coverage_power=cp).statistic})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "H_robustness.csv"), index=False)
    print(df.round(5).to_string(index=False))
    return df


# ---------------------------------------------------------------- figures
def figures(A, B, Ddf, Cvars):
    try:
        import plotting
    except Exception:
        sys.path.insert(0, os.path.join(ROOT, "MMD"))
        import plotting
    x = list(range(len(A)))
    plotting.lines(os.path.join(FIG, "A_performance.svg"), x,
                   [("AUROC", A.auroc.tolist()), ("lift/10", (A.lift / 10).tolist())],
                   "Performance by era", "era index (control, 2017-19, 2020-22)",
                   "value", ylim=(0, 1.0))
    plotting.lines(os.path.join(FIG, "B_channels.svg"), list(range(len(B))),
                   [(c, B[f"{c}_mmd2"].tolist()) for c in C.CHANNELS],
                   "Monitor distance by era (reference = 2014-2016)",
                   "target era", "MMD^2", ylim=(0, float(B[[f"{c}_mmd2" for c in C.CHANNELS]]
                                                        .to_numpy().max()) * 1.2))
    plotting.lines(os.path.join(FIG, "D_distance.svg"), [1, 2, 3, 4],
                   [("dynamic", Ddf.dynamic_mmd2.tolist())],
                   "Drift distance by hour band", "band (0-6,6-12,12-18,18-24h)", "MMD^2",
                   ylim=(0, float(Ddf.dynamic_mmd2.max()) * 1.2))
    plotting.lines(os.path.join(FIG, "D_harm.svg"), [1, 2, 3, 4],
                   [("delta AUROC", Ddf.d_auroc.tolist())],
                   "Harm by hour band", "band (0-6,6-12,12-18,18-24h)", "delta AUROC",
                   ylim=(min(Ddf.d_auroc.min() * 1.3, -0.01), 0.02), baseline=0.0)
    plotting.bars(os.path.join(FIG, "C_variables.svg"),
                  Cvars.feature.head(12).tolist(), Cvars.statistic.head(12).tolist(),
                  "Per-variable MMD (2017-19 vs 2014-16)")


def main():
    global T0, pool_hidden
    T0 = time.time()
    rng = np.random.default_rng(2024)

    print("loading delivery ...", flush=True)
    df = D.load_hourly()
    frames = D.split_roles(df)
    print(f"   {len(df)} rows, roles: { {r: len(frames[r]) for r in D.ROLES} }")

    print("\n=== A. cohort and performance ===", flush=True)
    A = section_A(frames)

    print("\n=== hidden representations (cached) ===", flush=True)
    pool = {}
    for r in D.ROLES:
        pool[r] = D.sample_stays(frames[r], N_POOL, np.random.default_rng(7))
    pool_hidden = {r: hidden_cached(r, pool[r]) for r in D.ROLES}

    print("\n=== B. monitor distance per era ===", flush=True)
    Braw, B = section_B(pool, np.random.default_rng(101))

    print("\n=== C. localisation ===", flush=True)
    Cvars, Cwin = section_C(pool, np.random.default_rng(102))

    print("\n=== D. temporal alignment ===", flush=True)
    Ddf = section_D(frames, pool, np.random.default_rng(103))

    print("\n=== E. inference unit ===", flush=True)
    E = section_E(pool, np.random.default_rng(104), reps=40)

    print("\n=== F. size calibration ===", flush=True)
    F = section_F(pool, np.random.default_rng(105), reps=100)

    print("\n=== G. prevalence decomposition ===", flush=True)
    G = section_G(frames)

    print("\n=== H. robustness ===", flush=True)
    H = section_H(pool, np.random.default_rng(106))

    print("\n=== figures ===", flush=True)
    try:
        figures(A, B, Ddf, Cvars)
        print("   ok")
    except Exception as e:
        print("   figures failed:", repr(e))

    print(f"\ntotal {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
