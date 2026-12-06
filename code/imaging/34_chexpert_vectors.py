"""CheXpert vectors — apply the NIH-trained probe to a second institution.

The probe is used unchanged: it was fitted on NIH train only, so applying it to
CheXpert is a genuine cross-site deployment. TAE is standardised on the CheXpert
reference split, because within-site monitoring is relative to the site's own
baseline.

Rows 0-2999 -> control (reference + spare), rows 3000-5999 -> monitored pool.

Run:  python 34_chexpert_vectors.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "imagenet_features")
OUT = os.path.join(HERE, "outputs")
CHX = os.path.join(HERE, "chexpert")
LEVELS = ["1.00", "0.95", "0.92", "0.91", "0.90", "0.85", "0.80", "0.70"]
N_CONTROL = 3000


def main() -> None:
    ck = np.load(os.path.join(HERE, "models", "probe_imagenet.npz"), allow_pickle=True)
    mu, sd, W, b = ck["mu"], ck["sd"], ck["W"], ck["b"]
    labels = [str(x) for x in ck["labels"]]

    feats = {lv: np.load(os.path.join(FEAT, f"chex_{lv}.npy")) for lv in LEVELS}
    base = feats["1.00"]
    tae_mu, tae_sd = base[:N_CONTROL].mean(0), base[:N_CONTROL].std(0) + 1e-8

    out = {}
    meta = {}
    for lv in LEVELS:
        X = feats[lv]
        Z = (X - mu) / sd
        probs = (1.0 / (1.0 + np.exp(-(Z @ W.T + b)))).astype(np.float32)
        tae = ((X - tae_mu) / tae_sd).astype(np.float32)
        out[f"p_control_{lv}"] = probs[:N_CONTROL]
        out[f"t_control_{lv}"] = tae[:N_CONTROL]
        out[f"p_test_{lv}"] = probs[N_CONTROL:]
        out[f"t_test_{lv}"] = tae[N_CONTROL:]
        eff = labels.index("Effusion") if "Effusion" in labels else 0
        meta[lv] = {"prob_effusion_mean": float(probs[:, eff].mean()),
                    "prob_effusion_sd": float(probs[:, eff].std())}
        print("  %-5s probs %s  tae %s  mean p(Effusion) %.3f"
              % (lv, probs.shape, tae.shape, meta[lv]["prob_effusion_mean"]), flush=True)

    np.savez_compressed(os.path.join(OUT, "chex_vectors.npz"), labels=np.array(labels), **out)
    with open(os.path.join(CHX, "vectors_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"n_control": N_CONTROL, "levels": meta, "labels": labels}, fh, indent=2)
    print("saved outputs/chex_vectors.npz")


if __name__ == "__main__":
    main()
