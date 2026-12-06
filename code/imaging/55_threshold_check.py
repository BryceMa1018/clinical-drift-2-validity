"""How much does the empirical CUSUM threshold cost?

The threshold is the 99th percentile of a bootstrap distribution built from 200
shadow draws. Two separate errors are mixed in there:

  (a) Monte-Carlo error in the quantile itself — with 200 bootstrap maxima, the 99th
      percentile sits between the 2nd and 3rd largest value;
  (b) sampling error because the shadow period only yields 200 underlying draws.

This script separates them on one representative replication and reports the
false-alarm rate implied by each threshold, so the paper can state honestly what the
q99 rule buys and what it does not.

Run:  python 55_threshold_check.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

import drift_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FEAT = os.path.join(HERE, "imagenet_features")

N_REF = 1500
SHADOW = 1500
WIN = 150
N_WIN = 10
DRAWS = 200


def main() -> None:
    X = np.load(os.path.join(OUT, "vectors_in.npz"), allow_pickle=True)
    # TAE channel, one representative draw
    ctl = np.load(os.path.join(FEAT, "control.npy"))
    rng = np.random.default_rng(11000)
    perm = rng.permutation(len(ctl))
    ref = ctl[perm][:N_REF]
    shadow = ctl[perm][N_REF:N_REF + SHADOW]

    m = L.MMD(ref, shadow)
    rng_s = np.random.default_rng(11001)
    draws = np.array([m.stat(rng_s.choice(SHADOW, WIN, replace=False)) for _ in range(DRAWS)])
    mu, sd = float(draws.mean()), float(draws.std(ddof=1))
    print("shadow draws: mean %.5f  sd %.5f" % (mu, sd), flush=True)

    def maxima(n_boot, seed):
        r = np.random.default_rng(seed)
        out = []
        for _ in range(n_boot):
            up, dn = L.cusum(r.choice(draws, N_WIN, replace=True), mu, sd)
            out.append(max(up.max(), -dn.min()))
        return np.array(out)

    h200 = float(np.quantile(maxima(200, 1), 0.99))
    big = maxima(20000, 2)
    h_big = float(np.quantile(big, 0.99))
    # spread of the 200-draw estimator itself, over independent Monte-Carlo seeds
    hs = [float(np.quantile(maxima(200, 100 + k), 0.99)) for k in range(40)]
    print("h (n_boot=200, one realisation) : %.3f" % h200)
    print("h (n_boot=20000, same draws)    : %.3f" % h_big)
    print("h across 40 MC seeds (n_boot=200): mean %.3f  sd %.3f  range [%.3f, %.3f]"
          % (np.mean(hs), np.std(hs), min(hs), max(hs)), flush=True)

    # implied false-alarm rate: fresh null streams scored against each threshold
    r = np.random.default_rng(999)
    streams = []
    for _ in range(4000):
        up, dn = L.cusum(r.choice(draws, N_WIN, replace=True), mu, sd)
        streams.append(max(up.max(), -dn.min()))
    streams = np.array(streams)

    res = {
        "h_200": h200, "h_big": h_big,
        "h_mc_mean": float(np.mean(hs)), "h_mc_sd": float(np.std(hs)),
        "fpr_h200": float((streams > h200).mean()),
        "fpr_big": float((streams > h_big).mean()),
        "fpr_mc_mean": float(np.mean([(streams > h).mean() for h in hs])),
    }
    print("\nimplied false-alarm rate:")
    print("  using one 200-boot threshold      : %.2f%%" % (100 * res["fpr_h200"]))
    print("  using the 20,000-boot threshold   : %.2f%%" % (100 * res["fpr_big"]))
    print("  averaged over 40 200-boot draws   : %.2f%%" % (100 * res["fpr_mc_mean"]))

    with open(os.path.join(OUT, "threshold_check.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nwrote outputs/threshold_check.json")


if __name__ == "__main__":
    main()
