# Shadow-calibrated repeats

repeats=100, permutations=200, windows 10x150, reference 1500, shadow 1500

| method | regime | detection rate | SPC alarm rate | median delay |
|---|---|---|---|---|
| TAE | strong | 100% | 100% | 0 |
| TAE | mild | 82% | 97% | 1 |
| TAE | label | 69% | 14% | 2 |
| TAE | **null (FPR)** | - | 3% | - |
| BBSD | strong | 100% | 100% | 0 |
| BBSD | mild | 29% | 45% | 2 |
| BBSD | label | 100% | 100% | 0 |
| BBSD | **null (FPR)** | - | 2% | - |
| JOINT | strong | 100% | 100% | 0 |
| JOINT | mild | 83% | 97% | 1 |
| JOINT | label | 99% | 66% | 2 |
| JOINT | **null (FPR)** | - | 3% | - |
