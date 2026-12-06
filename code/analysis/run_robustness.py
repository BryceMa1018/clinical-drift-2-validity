"""Robustness of the natural-drift distance to the window and the coverage exponent,
for both target eras.

Overwrites analysis/out/H_robustness.csv with a `target` column.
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

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
N = 600


def main():
    t0 = time.time()
    df = D.load_hourly()
    fr = D.split_roles(df)
    rng = np.random.default_rng(106)
    ref = D.sample_stays(fr["control"], N, rng)
    targets = {t: D.sample_stays(fr[t], N, rng) for t in ("test1", "test2")}

    rows = []
    for tgt, tdf in targets.items():
        for w in (12.0, 24.0, 48.0):
            ch, _ = C.build({"a": ref, "b": tdf}, want=("dynamic",), window=w)
            r = C.mmd(ch["a"]["dynamic"], ch["b"]["dynamic"], window=w)
            rows.append({"target": tgt, "config": f"window={w:g}", "mmd2": r.statistic})
        for cp in (0.0, 2.0, 4.0):
            ch, _ = C.build({"a": ref, "b": tdf}, want=("dynamic",))
            r = C.mmd(ch["a"]["dynamic"], ch["b"]["dynamic"], coverage_power=cp)
            rows.append({"target": tgt, "config": f"coverage^{cp:g}", "mmd2": r.statistic})
        print(f"  {tgt} done [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "H_robustness.csv"), index=False)
    print("\n" + out.pivot_table(index="config", columns="target",
                                 values="mmd2").round(5).to_string())


if __name__ == "__main__":
    main()
