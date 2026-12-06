"""Step 4 — export the two vector sets every detector consumes.

    probs[sample, 14]   classifier head, sigmoid        -> BBSD input
    tae[sample, 256]    autoencoder bottleneck          -> TAE input

Written for: control, test_syn, test_gamma070, test_gamma090, test_ap.
Row order matches cache/names_<split>.csv (patient_id order).

Run:  python 04_export_vectors.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "outputs")
CROP = 128
BATCH = 256


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    torch.set_num_threads(16)
    os.makedirs(OUT, exist_ok=True)
    clf_mod = load_module("clf", os.path.join(HERE, "02_train_classifier.py"))
    ae_mod = load_module("ae", os.path.join(HERE, "03_train_autoencoder.py"))

    ck = torch.load(os.path.join(MODELS, "classifier.pt"), weights_only=False)
    clf = clf_mod.SmallCNN()
    clf.load_state_dict(ck["model"])
    clf.eval()
    print("classifier epoch %d, control macro-AUROC %.4f" % (ck["epoch"], ck["control_macro_auc"]))

    ack = torch.load(os.path.join(MODELS, "autoencoder.pt"), weights_only=False)
    ae = ae_mod.AutoEncoder()
    ae.load_state_dict(ack["model"])
    ae.eval()

    sets = ["control", "test_syn", "test_gamma070", "test_gamma090", "test_ap"]
    names_file = {"control": "control", "test_syn": "test_syn", "test_gamma070": "test_syn",
                  "test_gamma090": "test_syn", "test_ap": "test_ap"}
    probs, taes = {}, {}
    with torch.no_grad():
        for name in sets:
            X = np.load(os.path.join(CACHE, f"{name}.npy"))
            P, Z = [], []
            for i in range(0, len(X), BATCH):
                crops = X[i:i + BATCH, 16:16 + CROP, 16:16 + CROP]
                xb = torch.from_numpy(crops).float().unsqueeze(1) / 255.0
                P.append(torch.sigmoid(clf(xb)).numpy())
                Z.append(ae.encoder(xb).numpy())
            probs[name] = np.concatenate(P).astype(np.float32)
            taes[name] = np.concatenate(Z).astype(np.float32)
            print("  %-14s probs %s  tae %s" % (name, probs[name].shape, taes[name].shape), flush=True)

    np.savez_compressed(os.path.join(OUT, "vectors.npz"),
                        **{f"p_{k}": v for k, v in probs.items()},
                        **{f"t_{k}": v for k, v in taes.items()})

    # quick sanity numbers for the report
    meta = {}
    for name in sets:
        df = pd.read_csv(os.path.join(CACHE, f"names_{names_file[name]}.csv"))
        y = np.array([[l in s.split("|") for l in clf_mod.LABELS] for s in df["labels"]])
        meta[name] = {"n": int(len(df)), "effusion_prevalence": float(y[:, 2].mean()),
                      "prob_effusion_mean": float(probs[name][:, 2].mean())}
    with open(os.path.join(OUT, "vectors_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"classifier": {"epoch": ck["epoch"], "control_macro_auc": ck["control_macro_auc"]},
                   "sets": meta}, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
