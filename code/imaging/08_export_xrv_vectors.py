"""Phase 0.4 — build the vectors the detectors consume, from the pretrained backbone.

    p_*  12 x sigmoid(probe)        -> BBSD input   (no scaler needed, they are probabilities)
    t_*  512-d ResNetAE bottleneck  -> TAE input    (z-scored on control, dims differ wildly)

Written to outputs/vectors_xrv.npz with the same key names as vectors.npz, so the
three test scripts run unchanged by pointing them at this file.

Run:  python 08_export_xrv_vectors.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

ROOT = r"D:\image_data_mjb"
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "xrv_features")
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "outputs")
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
SETS = ["control", "test_syn", "test_gamma070", "test_gamma090"]
ALL_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]


def main() -> None:
    ck = np.load(os.path.join(MODELS, "probe.npz"), allow_pickle=True)
    mu, sd, W, b, labels = ck["mu"], ck["sd"], ck["W"], ck["b"], [str(x) for x in ck["labels"]]
    print("probe:", W.shape, "labels:", labels)

    out = {}
    meta = {}
    tae_mu = tae_sd = None
    for name in SETS:
        X = np.load(os.path.join(FEAT, f"{name}_cls.npy"))
        Z = (X - mu) / sd
        logit = Z @ W.T + b
        out[f"p_{name}"] = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)

        T = np.load(os.path.join(FEAT, f"{name}_tae.npy"))
        if tae_mu is None:                      # control defines the TAE scaler
            tae_mu, tae_sd = T.mean(0), T.std(0) + 1e-8
        out[f"t_{name}"] = ((T - tae_mu) / tae_sd).astype(np.float32)
        print("  %-14s p %s  t %s" % (name, out[f"p_{name}"].shape, out[f"t_{name}"].shape), flush=True)

    np.savez_compressed(os.path.join(OUT, "vectors_xrv.npz"), labels=np.array(labels), **out)

    # sanity: calibration + how much the drift moves each block
    base = "test_syn"
    for other in ["test_gamma070", "test_gamma090"]:
        dp = out[f"p_{other}"] - out[f"p_{base}"]
        dt = out[f"t_{other}"] - out[f"t_{base}"]
        meta[other] = {
            "mean_abs_prob_shift": float(np.abs(dp).mean()),
            "mean_abs_tae_shift": float(np.abs(dt).mean()),
            "tae_relative_change": float(np.linalg.norm(dt, axis=1).mean()
                                         / (np.linalg.norm(out[f"t_{base}"], axis=1).mean() + 1e-9)),
        }
        print("  %-14s |dp| %.5f  |dt| %.4f  TAE rel %.3f"
              % (other, meta[other]["mean_abs_prob_shift"],
                 meta[other]["mean_abs_tae_shift"], meta[other]["tae_relative_change"]))

    with open(os.path.join(OUT, "vectors_xrv_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"labels": labels,
                   "effusion_mean_prob": {n: float(out[f"p_{n}"][:, labels.index("Effusion")].mean())
                                          for n in SETS},
                   "drift_magnitude": meta}, fh, indent=2)
    print("saved outputs/vectors_xrv.npz")


if __name__ == "__main__":
    main()
