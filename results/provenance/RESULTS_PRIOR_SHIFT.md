# Label-prior shift: what actually changes

Effusion scores on 3000 test images; threshold 0.026 (90% sensitivity at the natural prevalence 0.044); prevalence reweighted exactly.

| prevalence | AUROC | AUPRC | Brier | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|
| 0.044 | 0.8569 | 0.3849 | 0.0347 | 0.902 | 0.574 | 0.089 | 0.992 |
| 0.060 | 0.8569 | 0.4408 | 0.0461 | 0.902 | 0.574 | 0.119 | 0.989 |
| 0.100 | 0.8569 | 0.5397 | 0.0745 | 0.902 | 0.574 | 0.190 | 0.981 |
| 0.150 | 0.8569 | 0.6219 | 0.1102 | 0.902 | 0.574 | 0.272 | 0.971 |
| 0.200 | 0.8569 | 0.6813 | 0.1458 | 0.902 | 0.574 | 0.346 | 0.959 |
| 0.250 | 0.8569 | 0.7273 | 0.1814 | 0.902 | 0.574 | 0.414 | 0.946 |
