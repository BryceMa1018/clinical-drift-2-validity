# Operator sweep: detectability vs harm

Clean macro AUROC = 0.7238; 30 repeats per operator

| operator | MMD² (TAE) | TAE alarm | MMD² (BBSD) | BBSD alarm | Δ macro AUROC |
|---|---|---|---|---|---|
| blur | 0.20353 | 100% | 0.08111 | 100% | -0.0216 |
| noise | 0.36967 | 100% | 0.35475 | 100% | -0.0732 |
| jpeg | 0.14617 | 100% | 0.09729 | 100% | -0.0199 |
| down | 0.15723 | 100% | 0.04925 | 100% | -0.0142 |
