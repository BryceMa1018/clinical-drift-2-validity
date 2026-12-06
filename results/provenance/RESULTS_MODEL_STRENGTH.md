# Model strength: per-finding AUROC and harm across arms

## Per-finding AUROC on the test split

| finding | positives | frozen ImageNet | CXR-pretrained |
|---|---|---|---|
| Effusion | 133 | 0.857 | 0.913 |
| Cardiomegaly | 71 | 0.789 | 0.932 |
| Consolidation | 35 | 0.789 | 0.833 |
| Atelectasis | 158 | 0.753 | 0.771 |
| Pleural_Thickening | 75 | 0.719 | 0.717 |
| Mass | 122 | 0.713 | 0.870 |
| Pneumothorax | 23 | 0.709 | 0.756 |
| Emphysema | 26 | 0.709 | 0.558 |
| Fibrosis | 55 | 0.677 | 0.681 |
| Nodule | 166 | 0.630 | 0.688 |
| Infiltration | 330 | 0.616 | 0.625 |
| Pneumonia | 19 | 0.509 | 0.567 |

## Gamma-ladder harm by arm

| arm | clean macro AUROC | gamma 095 | gamma 092 | gamma 091 | gamma 090 | gamma 085 | gamma 080 | gamma 070 |
|---|---|---|---|---|---|---|---|---|
| ImageNet ResNet-18 (frozen, no leakage) | 0.706 | +0.0004 | +0.0002 | +0.0010 | +0.0012 | +0.0010 | +0.0007 | +0.0014 |
| TorchXRayVision DenseNet-121 (CXR-pretrained) | 0.743 | - | - | - | -0.0035 | - | - | -0.0276 |
