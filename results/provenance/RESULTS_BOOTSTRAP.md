# AUROC change with patient-level bootstrap CIs

1000 bootstrap resamples; paired where the same images are used.

| shift | delta macro AUROC | 95% CI |
|---|---|---|
| gamma 0.95 | +0.0004 | [-0.0007, +0.0016] |
| gamma 0.92 | +0.0002 | [-0.0013, +0.0019] |
| gamma 0.91 | +0.0010 | [-0.0006, +0.0027] |
| gamma 0.90 | +0.0012 | [-0.0005, +0.0029] |
| gamma 0.85 | +0.0010 | [-0.0015, +0.0036] |
| gamma 0.80 | +0.0007 | [-0.0029, +0.0039] |
| gamma 0.70 | +0.0014 | [-0.0038, +0.0069] |
| op jpeg | -0.0197 | [-0.0308, -0.0084] |
| op down | -0.0103 | [-0.0211, -0.0004] |
| op blur | -0.0177 | [-0.0296, -0.0071] |
| op noise | -0.0671 | [-0.0884, -0.0488] |
| CheXpert (cross-site) | -0.1283 | [-0.1930, -0.0938] |
