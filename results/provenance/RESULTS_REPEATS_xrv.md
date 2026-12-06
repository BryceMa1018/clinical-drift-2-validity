# 10-repeat experiment

repeats = 30, permutations = 300, alpha = 0.05

| method | regime | detection rate (p<0.05) | SPC alarm rate | median delay | mean MMD² ± sd |
|---|---|---|---|---|---|
| TAE | strong | 100% | 100% | 0 | 0.0134 ± 0.0010 |
| TAE | mild | 100% | 100% | 0 | 0.0009 ± 0.0002 |
| TAE | label | 67% | 63% | 3 | 0.0005 ± 0.0003 |
| BBSD | strong | 100% | 100% | 0 | 0.0113 ± 0.0011 |
| BBSD | mild | 50% | 90% | 1 | 0.0005 ± 0.0003 |
| BBSD | label | 100% | 100% | 0 | 0.0044 ± 0.0009 |
| JOINT | strong | 100% | 100% | 0 | 0.0132 ± 0.0010 |
| JOINT | mild | 100% | 100% | 0 | 0.0009 ± 0.0002 |
| JOINT | label | 97% | 100% | 1 | 0.0008 ± 0.0003 |
| TAE | **null stream** | — | 3% (false alarm) | — | — |
| BBSD | **null stream** | — | 17% (false alarm) | — | — |
| JOINT | **null stream** | — | 3% (false alarm) | — | — |
