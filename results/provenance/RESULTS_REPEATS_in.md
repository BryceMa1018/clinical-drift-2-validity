# 10-repeat experiment

repeats = 30, permutations = 300, alpha = 0.05

| method | regime | detection rate (p<0.05) | SPC alarm rate | median delay | mean MMD² ± sd |
|---|---|---|---|---|---|
| TAE | strong | 100% | 100% | 0 | 0.0034 ± 0.0002 |
| TAE | mild | 100% | 100% | 0 | 0.0003 ± 0.0001 |
| TAE | label | 100% | 100% | 1 | 0.0004 ± 0.0001 |
| BBSD | strong | 100% | 100% | 0 | 0.0085 ± 0.0008 |
| BBSD | mild | 73% | 97% | 1 | 0.0006 ± 0.0003 |
| BBSD | label | 100% | 100% | 0 | 0.0031 ± 0.0009 |
| JOINT | strong | 100% | 100% | 0 | 0.0034 ± 0.0002 |
| JOINT | mild | 100% | 100% | 0 | 0.0003 ± 0.0001 |
| JOINT | label | 100% | 100% | 0 | 0.0005 ± 0.0001 |
| TAE | **null stream** | — | 7% (false alarm) | — | — |
| BBSD | **null stream** | — | 20% (false alarm) | — | — |
| JOINT | **null stream** | — | 7% (false alarm) | — | — |
