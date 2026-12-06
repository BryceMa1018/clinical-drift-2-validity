"""CheXpert — build a 3,000-patient frontal manifest, then extract features.

Sampling matches the NIH protocol exactly: one frontal image per patient, at most
one study, so the two cohorts are constructed the same way. Labels are kept only
for reference; the drift detectors never see them.

Run:  python 32_chexpert_manifest.py [--n 3000]
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile

import numpy as np
import pandas as pd

ZIP = r"D:\image_data_mjb\raw\chexpert\archive.zip"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chexpert")
PREFIX = "CheXpert-v1.0-small/"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    with zipfile.ZipFile(ZIP) as z:
        with z.open("train.csv") as fh:
            df = pd.read_csv(fh)
    print("train.csv rows", len(df), "| columns", len(df.columns))

    df["patient"] = df["Path"].str.extract(r"(patient\d+)")
    df["frontal"] = df["Frontal/Lateral"].astype(str).str.strip().str.lower() == "frontal"
    print("frontals:", int(df["frontal"].sum()), "| patients:", df.loc[df["frontal"], "patient"].nunique())
    print("AP/PA among frontals:", df.loc[df["frontal"], "AP/PA"].value_counts(dropna=False).to_dict())

    fr = df[df["frontal"]].copy()
    # one image per patient: prefer a PA view, then the first study
    fr["is_pa"] = (fr["AP/PA"].astype(str).str.upper() == "PA").astype(int)
    fr = fr.sort_values(["patient", "is_pa", "Path"], ascending=[True, False, True])
    one = fr.groupby("patient", as_index=False).first()
    rng = np.random.default_rng(2026)
    if len(one) > args.n:
        one = one.iloc[rng.choice(len(one), args.n, replace=False)].reset_index(drop=True)
    one["zip_path"] = one["Path"].str.replace(PREFIX, "", regex=False)

    with zipfile.ZipFile(ZIP) as z:
        names = set(i.filename for i in z.infolist())
    missing = [p for p in one["zip_path"].head(50) if p not in names]
    print("path prefix check: first 50 missing ->", len(missing))
    if missing:
        print("  example csv path:", one["Path"].iloc[0])
        print("  example zip entry:", sorted(n for n in names if n.startswith("train/"))[0])

    keep = ["zip_path", "Path", "patient", "Sex", "Age", "AP/PA", "No Finding",
            "Cardiomegaly", "Pleural Effusion", "Atelectasis", "Edema",
            "Consolidation", "Pneumonia", "Pneumothorax"]
    one[keep].to_csv(os.path.join(OUT, "manifest.csv"), index=False)

    prev = {c: float(pd.to_numeric(one[c], errors="coerce").fillna(0).clip(0, 1).mean())
            for c in ["No Finding", "Cardiomegaly", "Pleural Effusion", "Atelectasis",
                      "Edema", "Consolidation", "Pneumonia", "Pneumothorax"]}
    meta = {"n": int(len(one)), "unique_patients": int(one["patient"].nunique()),
            "pa_fraction": float((one["AP/PA"].astype(str).str.upper() == "PA").mean()),
            "age_mean": float(pd.to_numeric(one["Age"], errors="coerce").mean()),
            "female_fraction": float((one["Sex"].astype(str).str.lower() == "female").mean()),
            "label_prevalence": prev}
    with open(os.path.join(OUT, "manifest_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
