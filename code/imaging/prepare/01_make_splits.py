"""Build train / control / test manifests for NIH ChestX-ray14 drift experiments.

Design
------
* One image per patient (lowest follow-up preferred) -> samples are i.i.d. and
  the three splits are patient-disjoint (no leakage).
* train / control / test_syn come from the PA pool and are stratified on
  sex x age-band x primary label, allocated in the ratio 4000 : 2000 : 2000.
* test_ap comes from the AP pool (patients disjoint from the other splits) and
  is matched to train's stratum composition, so the ONLY difference vs train is
  the acquisition view (PA -> AP portable). Its purpose is real heterogeneity.
* test_syn reuses the test_syn base images and applies label-preserving
  acquisition operators later (see 02_materialize.py).

Run:  python 01_make_splits.py
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import pandas as pd

RAW = r"D:\image_data_mjb\raw"
OUT = r"D:\image_data_mjb\analysis\nih_split"
SEED = 20261102
N_TRAIN, N_CONTROL, N_TEST, N_TEST_AP = 8000, 3000, 3000, 3000

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]
AGE_EDGES = [0, 18, 45, 65, 200]
AGE_NAMES = ["0-17", "18-44", "45-64", "65+"]


def load() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, "Data_Entry_2017_v2020.csv"))
    df.columns = [
        "image", "labels", "followup", "patient_id", "age", "sex", "view",
        "w", "h", "sx", "sy",
    ]
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0).astype(int)
    df["age_bin"] = pd.cut(df["age"], AGE_EDGES, labels=AGE_NAMES, right=False)
    df["age_bin"] = df["age_bin"].astype(str)
    df["label_list"] = df["labels"].str.split("|")
    df["primary"] = df["label_list"].str[0]
    df["n_labels"] = df["label_list"].apply(lambda x: 0 if x == ["No Finding"] else len(x))
    df["zip"] = pd.NA
    for z in sorted(os.listdir(RAW)):
        if not z.endswith(".zip"):
            continue
        import zipfile
        with zipfile.ZipFile(os.path.join(RAW, z)) as zf:
            names = {os.path.basename(n): z for n in zf.namelist() if not n.endswith("/")}
        df.loc[df["image"].isin(names), "zip"] = z
    missing = df["zip"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} images not found in any zip")
    df["stratum"] = df["sex"] + "|" + df["age_bin"] + "|" + df["primary"]
    return df


def one_per_patient(df: pd.DataFrame, view: str, exclude: set[int]) -> pd.DataFrame:
    sub = df[(df["view"] == view) & (~df["patient_id"].isin(exclude))]
    sub = sub.sort_values(["patient_id", "followup", "image"])
    return sub.groupby("patient_id", as_index=False).first()


def proportional_alloc(weights: dict[str, float], capacity: dict[str, int], n: int) -> dict[str, int]:
    """Allocate n items over strata proportionally to weights, never above capacity."""
    alloc = {k: 0 for k in capacity}
    remaining = n
    while remaining > 0:
        open_keys = [k for k in capacity if alloc[k] < capacity[k]]
        if not open_keys:
            break
        total_w = sum(weights.get(k, 0.0) for k in open_keys)
        if total_w <= 0:
            # fall back to capacity-proportional
            total_w = sum(capacity[k] - alloc[k] for k in open_keys)
            w = {k: (capacity[k] - alloc[k]) / total_w for k in open_keys}
        else:
            w = {k: weights.get(k, 0.0) / total_w for k in open_keys}
        # ideal share of what is still to be placed
        ideal = {k: remaining * w[k] for k in open_keys}
        add = {k: min(int(np.floor(ideal[k])), capacity[k] - alloc[k]) for k in open_keys}
        if sum(add.values()) == 0:
            # largest remainder, one unit at a time
            k = max(open_keys, key=lambda x: (ideal[x] - np.floor(ideal[x]), x))
            add[k] = 1
        for k, v in add.items():
            alloc[k] += v
        remaining -= sum(add.values())
    return alloc


def three_way(pool: pd.DataFrame, targets: dict[str, int], rng: random.Random) -> pd.DataFrame:
    cap = pool["stratum"].value_counts().to_dict()
    strata = list(cap)
    total = sum(targets.values())
    weights = {k: cap[k] / sum(cap.values()) for k in strata}
    picks: dict[str, list[int]] = {s: [] for s in targets}
    used: set[int] = set()
    for split, n in targets.items():
        alloc = proportional_alloc(weights, cap, n)
        for k, cnt in alloc.items():
            if cnt == 0:
                continue
            cands = pool[pool["stratum"] == k]
            cands = cands[~cands["patient_id"].isin(used)]
            take = min(cnt, len(cands))
            chosen = cands.sample(take, random_state=rng.randrange(1 << 30))
            picks[split].extend(chosen.index.tolist())
            used |= set(chosen["patient_id"])
        assert len(picks[split]) == n, (split, len(picks[split]), n)
    out = pd.concat(
        [pool.loc[idx].assign(split=split) for split, idx in picks.items()]
    )
    return out.sort_values(["split", "patient_id"])


def matched_ap(ap_pool: pd.DataFrame, train_comp: pd.Series, n: int, rng: random.Random) -> pd.DataFrame:
    cap = ap_pool["stratum"].value_counts().to_dict()
    weights = {k: train_comp.get(k, 0) / train_comp.sum() for k in cap}
    alloc = proportional_alloc(weights, cap, n)
    rows = []
    used: set[int] = set()
    for k in sorted(alloc, key=lambda x: -alloc[x]):
        cnt = alloc[k]
        if cnt == 0:
            continue
        cands = ap_pool[ap_pool["stratum"] == k]
        cands = cands[~cands["patient_id"].isin(used)]
        take = min(cnt, len(cands))
        if take == 0:
            continue
        chosen = cands.sample(take, random_state=rng.randrange(1 << 30))
        rows.append(chosen)
        used |= set(chosen["patient_id"])
    out = pd.concat(rows)
    if len(out) < n:  # fill remaining with whatever AP patients are left
        extra = ap_pool[~ap_pool["patient_id"].isin(used)]
        need = n - len(out)
        out = pd.concat([out, extra.sample(min(need, len(extra)), random_state=SEED)])
    return out.assign(split="test_ap").sort_values("patient_id")


def ks_2samp(a, b) -> tuple[float, float]:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    n1, n2 = len(a), len(b)
    grid = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, grid, side="right") / n1
    cdf2 = np.searchsorted(b, grid, side="right") / n2
    d = float(np.max(np.abs(cdf1 - cdf2)))
    ne = n1 * n2 / (n1 + n2)
    lam = (np.sqrt(ne) + 0.12 + 0.11 / np.sqrt(ne)) * d
    p = 2 * sum((-1) ** (j - 1) * np.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def report(man: pd.DataFrame) -> dict:
    man = man.copy()
    man["label_list"] = man["labels"].str.split("|")
    splits = ["train", "control", "test_syn", "test_ap"]
    res: dict = {"splits": {}, "compare": {}}
    for s in splits:
        d = man[man["split"] == s]
        res["splits"][s] = {
            "n": len(d),
            "patients": int(d["patient_id"].nunique()),
            "age_mean": round(float(d["age"].mean()), 2),
            "age_median": float(d["age"].median()),
            "male_frac": round(float((d["sex"] == "M").mean()), 4),
            "view": d["view"].value_counts().to_dict(),
            "nofinding_frac": round(float((d["labels"] == "No Finding").mean()), 4),
            "mean_labels": round(float(d["n_labels"].mean()), 3),
            "label_prev": {l: round(float(d["label_list"].apply(lambda x, l=l: l in x).mean()), 4) for l in LABELS},
        }
    tr = man[man["split"] == "train"]
    for s in ["control", "test_syn", "test_ap"]:
        d = man[man["split"] == s]
        ds = {l: abs(d["label_list"].apply(lambda x, l=l: l in x).mean()
                     - tr["label_list"].apply(lambda x, l=l: l in x).mean()) for l in LABELS}
        ksd, ksp = ks_2samp(tr["age"], d["age"])
        res["compare"][s] = {
            "max_label_prev_diff_pp": round(100 * max(ds.values()), 2),
            "worst_label": max(ds, key=ds.get),
            "male_frac_diff_pp": round(100 * abs((d["sex"] == "M").mean() - (tr["sex"] == "M").mean()), 2),
            "age_ks_D": round(ksd, 4), "age_ks_p": round(ksp, 4),
            "nofinding_diff_pp": round(100 * abs((d["labels"] == "No Finding").mean()
                                                 - (tr["labels"] == "No Finding").mean()), 2),
        }
    return res


def main() -> None:
    global N_TRAIN, N_CONTROL, N_TEST, N_TEST_AP, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=N_TRAIN)
    ap.add_argument("--control", type=int, default=N_CONTROL)
    ap.add_argument("--test", type=int, default=N_TEST)
    ap.add_argument("--test-ap", type=int, default=N_TEST_AP)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    N_TRAIN, N_CONTROL, N_TEST, N_TEST_AP = args.train, args.control, args.test, args.test_ap
    OUT = args.out

    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    df = load()
    print("images", len(df), "patients", df["patient_id"].nunique())

    pa = one_per_patient(df, "PA", set())
    print("PA one-per-patient pool:", len(pa), "patients")
    ap_pool = one_per_patient(df, "AP", set())
    print("AP one-per-patient pool:", len(ap_pool), "patients")

    targets = {"train": N_TRAIN, "control": N_CONTROL, "test_syn": N_TEST}
    if sum(targets.values()) > len(pa):
        raise SystemExit("PA pool too small for the requested targets")
    man = three_way(pa, targets, rng)

    used = set(man["patient_id"])
    ap_free = ap_pool[~ap_pool["patient_id"].isin(used)]
    train_comp = man[man["split"] == "train"]["stratum"].value_counts()
    man_ap = matched_ap(ap_free, train_comp, min(N_TEST_AP, len(ap_free)), rng)
    man = pd.concat([man, man_ap], ignore_index=True)
    man = man.drop_duplicates(subset="patient_id", keep="first")

    cols = ["image", "zip", "patient_id", "split", "view", "sex", "age", "age_bin",
            "followup", "labels", "n_labels", "primary", "stratum"]
    man = man[cols].sort_values(["split", "patient_id"]).reset_index(drop=True)

    assert man.groupby("patient_id")["split"].nunique().max() == 1, "patient leaked across splits"

    man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    for s in ["train", "control", "test_syn", "test_ap"]:
        sub = man[man["split"] == s].reset_index(drop=True)
        sub.to_csv(os.path.join(OUT, f"{s}.csv"), index=False)
        print(f"{s:9s} n={len(sub):5d}  patients={sub['patient_id'].nunique():5d}")

    rep = report(man)
    with open(os.path.join(OUT, "split_report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)

    print("\n%-10s %5s %6s %9s %9s %6s" % ("split", "n", "age_mu", "male_frac", "no_find", "n_lab"))
    for s, v in rep["splits"].items():
        print("%-10s %5d %6.1f %9.4f %9.4f %6.2f" % (s, v["n"], v["age_mean"], v["male_frac"], v["nofinding_frac"], v["mean_labels"]))
    print("\nvs train:")
    for s, v in rep["compare"].items():
        print("  %-9s max|dPrev|=%.2fpp (%s)  dMale=%.2fpp  dNoFind=%.2fpp  age KS D=%.4f p=%.4f"
              % (s, v["max_label_prev_diff_pp"], v["worst_label"], v["male_frac_diff_pp"],
                 v["nofinding_diff_pp"], v["age_ks_D"], v["age_ks_p"]))


if __name__ == "__main__":
    main()
