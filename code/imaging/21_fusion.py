"""Fusion rule comparison, offline on the stored repeats.

The concatenation rule is scale-invariant and dilutes the small block, so it can
be *worse* than a single detector. This compares it with two proper combination
rules computed from the same per-repeat p-values:

    min-p with Sidak correction   p_fused = 1 - (1 - p_min)^2
    Fisher                        chi2 = -2(ln p_TAE + ln p_BBSD), df = 4

Sidak is conservative under the positive dependence the two detectors certainly
have (they see the same images), so it is safe to report without a joint
permutation null.

Run:  python 21_fusion.py [repeats_raw_in.json]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "repeats_raw_in.json")
ALPHA = 0.05


def main() -> None:
    raw = json.load(open(SRC, encoding="utf-8"))
    regimes = ["strong", "mild", "label"]
    by = {}
    for rec in raw:
        by.setdefault((rec["method"], rec["regime"]), []).append(rec)

    print("%-8s %-24s %-24s %-24s" % ("regime", "TAE", "BBSD", "fused (min-p Sidak)"))
    rows = []
    for regime in regimes:
        tae = [r["p"] for r in by[("TAE", regime)]]
        bbs = [r["p"] for r in by[("BBSD", regime)]]
        n = len(tae)
        det_t = np.mean([p is not None and p < ALPHA for p in tae])
        det_b = np.mean([p is not None and p < ALPHA for p in bbs])
        fused_sidak = [1 - (1 - min(a, b)) ** 2 for a, b in zip(tae, bbs)]
        det_f = np.mean([p < ALPHA for p in fused_sidak])
        fisher = [1 - chi2.cdf(-2 * (np.log(max(a, 1e-9)) + np.log(max(b, 1e-9))), 4)
                  for a, b in zip(tae, bbs)]
        det_fi = np.mean([p < ALPHA for p in fisher])
        concat = [r["p"] for r in by[("JOINT", regime)]]
        det_c = np.mean([p is not None and p < ALPHA for p in concat])
        print("%-8s %-24s %-24s %-24s  concat=%.0f%%  Fisher=%.0f%%"
              % (regime, "%.0f%%" % (100 * det_t), "%.0f%%" % (100 * det_b),
                 "%.0f%%" % (100 * det_f), 100 * det_c, 100 * det_fi))
        rows.append({"regime": regime, "TAE": det_t, "BBSD": det_b,
                     "concat": det_c, "minp_sidak": det_f, "fisher": det_fi, "n": n})

    lines = ["# Fusion rules", "",
             f"source: {os.path.basename(SRC)}, n = {rows[0]['n']} repeats per cell, alpha = {ALPHA}", "",
             "| drift | TAE | BBSD | concat (current) | min-p (Sidak) | Fisher |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %.0f%% | %.0f%% | %.0f%% | %.0f%% | %.0f%% |"
                     % (r["regime"], 100 * r["TAE"], 100 * r["BBSD"], 100 * r["concat"],
                        100 * r["minp_sidak"], 100 * r["fisher"]))
    lines += ["", "min-p / Fisher are computed from the same per-repeat p-values as the two "
                  "single detectors, so they cost nothing extra at deployment."]
    with open(os.path.join(HERE, "RESULTS_FUSION.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[6:]))


if __name__ == "__main__":
    main()
