# Fusion rules

source: repeats_raw_in.json, n = 30 repeats per cell, alpha = 0.05

| drift | TAE | BBSD | concat (current) | min-p (Sidak) | Fisher |
|---|---|---|---|---|---|
| strong | 100% | 100% | 100% | 100% | 100% |
| mild | 100% | 73% | 100% | 90% | 100% |
| label | 100% | 100% | 100% | 100% | 100% |

min-p / Fisher are computed from the same per-repeat p-values as the two single detectors, so they cost nothing extra at deployment.
