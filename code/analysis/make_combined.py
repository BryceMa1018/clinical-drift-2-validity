"""Collate the two arms into shared tables for the combined figures.

Nothing here is transcribed by hand: every number is parsed out of the file that owns it,
so a combined figure cannot silently disagree with its source.

  imaging  D:\\image_data_mjb\\nih_drift\\RESULTS_*.md
  sepsis   analysis/out/I_injection.csv, I_distance.csv

Outputs analysis/out/X_*.csv
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
NIH = r"D:\image_data_mjb\nih_drift"


def md_table(path, header_contains):
    """return the rows of the first markdown table whose header contains all the tokens"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    lines = [l.strip() for l in open(path, encoding="utf-8").read().split("\n")]
    for i, l in enumerate(lines):
        if not l.startswith("|"):
            continue
        cells = [c.strip() for c in l.strip("|").split("|")]
        if all(any(t.lower() in c.lower() for c in cells) for t in header_contains):
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip("|").split("|")])
                j += 1
            return cells, rows
    raise ValueError(f"no table with {header_contains} in {path}")


def num(s):
    s = s.replace("**", "").replace("−", "-").replace("+", "")
    m = re.search(r"-?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan


def ci(s):
    s = s.replace("−", "-").replace("**", "")
    m = re.findall(r"-?\d+\.?\d*", s)
    return (float(m[0]), float(m[1])) if len(m) >= 2 else (np.nan, np.nan)


def imaging_harm():
    """gamma ladder (one model, one cohort) + the cross-site point"""
    p = os.path.join(NIH, "RESULTS_GAMMA_EXTREME.md")
    head, rows = md_table(p, ["gamma", "MMD", "delta"])
    recs = []
    for r in rows:
        g = num(r[0])
        lo, hi = ci(r[4])
        recs.append({"arm": "imaging", "kind": "acquisition", "label": f"gamma {g:.2f}",
                     "mmd2": num(r[1]), "harm": num(r[3]), "lo": lo, "hi": hi})
    # cross-site: distance from RESULTS_CHEXPERT.md, harm and CI from RESULTS_BOOTSTRAP.md
    # (paired patient-level bootstrap; the raw difference of macro AUROCs is -0.161 and is
    #  not paired, so we use the bootstrap estimate as the primary)
    _, xr = md_table(os.path.join(NIH, "RESULTS_CHEXPERT.md"), ["cross-site", "MMD"])
    xsite_mmd = None
    for r in xr:
        if r[0].strip().upper().startswith("TAE"):
            xsite_mmd = num(r[1])
    _, br = md_table(os.path.join(NIH, "RESULTS_BOOTSTRAP.md"), ["shift", "delta"])
    boot = {r[0]: (num(r[1]), *ci(r[2])) for r in br}
    h, lo, hi = boot["CheXpert (cross-site)"]
    recs.append({"arm": "imaging", "kind": "cross_site", "label": "cross-site (CheXpert)",
                 "mmd2": xsite_mmd, "harm": h, "lo": lo, "hi": hi})

    # four realistic pipeline degradations: distance from RESULTS_OPERATORS.md,
    # harm and CI from RESULTS_BOOTSTRAP.md
    _, orows = md_table(os.path.join(NIH, "RESULTS_OPERATORS.md"),
                        ["operator", "MMD", "alarm"])
    key = {"blur": "op blur", "noise": "op noise", "jpeg": "op jpeg", "down": "op down"}
    for r in orows:
        op = r[0].strip()
        if op not in key:
            continue
        h, lo, hi = boot[key[op]]
        recs.append({"arm": "imaging", "kind": "degradation",
                     "label": f"{op} degradation", "mmd2": num(r[1]),
                     "harm": h, "lo": lo, "hi": hi})
    return pd.DataFrame(recs)


def sepsis_harm():
    I = pd.read_csv(os.path.join(OUT, "I_injection.csv"))
    D = pd.read_csv(os.path.join(OUT, "I_distance.csv"))
    m = I.merge(D.drop(columns=["kind", "level"]), on="shift", how="left")
    kind = np.where(m["kind"].isin(["gcs_default", "combo_default"]), "damaging",
                    np.where(m["shift"] == "none", "null", "benign"))
    return pd.DataFrame({"arm": "sepsis", "kind": kind, "label": m["shift"],
                         "mmd2": m["dynamic_mmd2"], "harm": m["d_auroc"],
                         "lo": m["d_lo"], "hi": m["d_hi"]})


def saturation():
    """detection rate against the size of the shift, both arms"""
    recs = []
    head, rows = md_table(os.path.join(NIH, "RESULTS_DOSE.md"), ["gamma", "TAE", "BBSD"])
    _, g = md_table(os.path.join(NIH, "RESULTS_GAMMA_EXTREME.md"), ["gamma", "MMD"])
    mmd = {f"{num(r[0]):.2f}": num(r[1]) for r in g}
    for r in rows:
        ga = f"{num(r[0]):.2f}"
        recs.append({"arm": "imaging", "shift": f"gamma {ga}",
                     "mmd2": mmd.get(ga, np.nan), "channel": "input (TAE)",
                     "detect": num(r[1]) / 100.0})
        recs.append({"arm": "imaging", "shift": f"gamma {ga}",
                     "mmd2": mmd.get(ga, np.nan), "channel": "output (BBSD)",
                     "detect": num(r[2]) / 100.0})

    I = pd.read_csv(os.path.join(OUT, "I_injection.csv"))
    D = pd.read_csv(os.path.join(OUT, "I_distance.csv"))
    m = I.merge(D.drop(columns=["kind", "level"]), on="shift", how="left")
    for _, r in m.iterrows():
        for ch, col in (("static", "static_detect"), ("dynamic", "dynamic_detect"),
                        ("hidden", "hidden_detect"), ("output", "output_detect")):
            recs.append({"arm": "sepsis", "shift": r["shift"],
                         "mmd2": r["dynamic_mmd2"], "channel": ch, "detect": r[col]})
    return pd.DataFrame(recs)


def metric():
    """the same shift judged by two metrics"""
    recs = []
    head, rows = md_table(os.path.join(NIH, "RESULTS_PRIOR_SHIFT.md"),
                          ["prevalence", "AUROC", "AUPRC"])
    base = rows[0]
    for r in rows:
        recs.append({"arm": "imaging", "setting": f"prevalence {num(r[0]):.3f}",
                     "auroc": num(r[1]), "auprc": num(r[2]),
                     "d_auroc": num(r[1]) - num(base[1]),
                     "d_auprc": num(r[2]) - num(base[2]),
                     "ppv": num(r[6])})
    I = pd.read_csv(os.path.join(OUT, "I_injection.csv"))
    base_ap = float(I.loc[I["shift"] == "none", "auprc"].iloc[0])
    for _, r in I.iterrows():
        if r["shift"] in ("none", "chart_delay", "combo_default", "gcs_default_100",
                          "temp_fahrenheit", "labs_all_missing"):
            recs.append({"arm": "sepsis", "setting": r["shift"],
                         "auroc": r["auroc"], "auprc": r["auprc"],
                         "d_auroc": r["d_auroc"], "d_auprc": r["auprc"] - base_ap,
                         "ppv": np.nan})
    return pd.DataFrame(recs)


def main():
    h = pd.concat([imaging_harm(), sepsis_harm()], ignore_index=True)
    h.to_csv(os.path.join(OUT, "X_harm.csv"), index=False)
    print("X_harm.csv", h.shape)
    print(h[["arm", "kind", "label", "mmd2", "harm"]].to_string(index=False))

    s = saturation()
    s.to_csv(os.path.join(OUT, "X_saturation.csv"), index=False)
    print("\nX_saturation.csv", s.shape)

    m = metric()
    m.to_csv(os.path.join(OUT, "X_metric.csv"), index=False)
    print("\nX_metric.csv", m.shape)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
