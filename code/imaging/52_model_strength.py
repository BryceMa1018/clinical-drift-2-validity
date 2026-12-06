"""Model strength: where the macro-AUROC comes from, and whether it changes the harm.

Two outputs:

1. Per-finding AUROC on the test split for both arms, with positive counts, so the
   macro can be read as "which findings drag it down" rather than as a single number.

2. The gamma-ladder harm recomputed on the stronger, radiograph-pretrained arm. The
   main arm is a frozen ImageNet probe (macro 0.706); the sensitivity arm is a
   TorchXRayVision DenseNet-121 probe (macro 0.743). If the "no harm" result were an
   artefact of a weak model, this is where it would show.

Run:  python 52_model_strength.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\image_data_mjb"
SPLIT = os.path.join(ROOT, "analysis", "nih_split")
OUT = os.path.join(HERE, "outputs")

ARMS = [
    ("ImageNet ResNet-18 (frozen, no leakage)", "vectors_in.npz", "probe_imagenet.npz"),
    ("TorchXRayVision DenseNet-121 (CXR-pretrained)", "vectors_xrv.npz", "probe.npz"),
]
GAMMAS = ["095", "092", "091", "090", "085", "080", "070"]


def auc(s, y):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 10 or n0 < 10:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro(P, Y, names):
    vals = [auc(P[:, j], Y[:, j]) for j in range(len(names))]
    keep = [v for v in vals if v is not None]
    return float(np.mean(keep)) if keep else float("nan"), vals


def main() -> None:
    df = pd.read_csv(os.path.join(SPLIT, "test_syn.csv")).sort_values("patient_id").reset_index(drop=True)

    per_label = {}
    harm = {}
    summary = []
    for label, vec, probe in ARMS:
        V = np.load(os.path.join(OUT, vec), allow_pickle=True)
        ck = np.load(os.path.join(HERE, "models", probe), allow_pickle=True)
        names = [str(x) for x in ck["labels"]]
        Y = np.stack([df["labels"].str.contains(n, regex=False).to_numpy().astype(int)
                      for n in names], axis=1)
        base, vals = macro(V["p_test_syn"], Y, names)
        per_label[label] = {n: {"pos": int(Y[:, j].sum()), "auc": vals[j]}
                            for j, n in enumerate(names)}

        row = {"arm": label, "clean_macro": base, "levels": {}}
        for g in GAMMAS:
            key = f"p_test_gamma{g}"
            if key not in V.files:
                continue
            m, _ = macro(V[key], Y, names)
            row["levels"][g] = m - base
        harm[label] = row
        summary.append((label, base, row["levels"]))
        print("  %-46s clean %.4f  " % (label, base)
              + "  ".join("g%s %+.4f" % (g, v) for g, v in row["levels"].items()), flush=True)

    with open(os.path.join(OUT, "model_strength.json"), "w", encoding="utf-8") as fh:
        json.dump({"per_label": per_label, "harm": harm}, fh, indent=2)

    findings = sorted(per_label[ARMS[0][0]].items(), key=lambda kv: -(kv[1]["auc"] or 0))
    lines = ["# Model strength: per-finding AUROC and harm across arms", "",
             "## Per-finding AUROC on the test split", "",
             "| finding | positives | frozen ImageNet | CXR-pretrained |", "|---|---|---|---|"]
    for name, info in findings:
        a2 = per_label[ARMS[1][0]].get(name, {}).get("auc")
        lines.append("| %s | %d | %s | %s |"
                     % (name, info["pos"],
                        "-" if info["auc"] is None else "%.3f" % info["auc"],
                        "-" if a2 is None else "%.3f" % a2))
    lines += ["", "## Gamma-ladder harm by arm", "",
              "| arm | clean macro AUROC | " + " | ".join("gamma " + g for g in GAMMAS) + " |",
              "|---|---|" + "---|" * len(GAMMAS)]
    for label, base, levels in summary:
        cells = ["%+.4f" % levels[g] if g in levels else "-" for g in GAMMAS]
        lines.append("| %s | %.3f | %s |" % (label, base, " | ".join(cells)))
    with open(os.path.join(HERE, "RESULTS_MODEL_STRENGTH.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote RESULTS_MODEL_STRENGTH.md")


if __name__ == "__main__":
    main()
