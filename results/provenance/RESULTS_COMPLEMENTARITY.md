# Complementarity matrix (no retraining, same model)

| drift | TAE | BBSD | TAE+BBSD |
|---|---|---|---|
| strong acquisition (gamma 0.70) | w6 (delay 0) | w6 (delay 0) | w6 (delay 0) |
| mild acquisition (gamma 0.90) | w6 (delay 0) | w7 (delay 1) | w6 (delay 0) |
| label prior 4% -> 25% | — | w6 (delay 0) | w8 (delay 2) |

`w6` = first alarm window; delay = alarm - 6; `—` = no alarm.

MMD² (discrete test):

| drift | TAE | BBSD | TAE+BBSD |
|---|---|---|---|
| strong acquisition (gamma 0.70) | 0.0146 | 0.0119 | 0.0145 |
| mild acquisition (gamma 0.90) | 0.0015 | 0.0005 | 0.0015 |
| label prior 4% -> 25% | 0.0005 | 0.0055 | 0.0009 |
