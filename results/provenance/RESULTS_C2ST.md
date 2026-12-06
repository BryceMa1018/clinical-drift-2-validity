# Baseline: classifier two-sample test (C2ST)

30 repeats, 100 shadow draws, same windows / shadow / q99 rule as the MMD detector

| method | regime | alarm rate | median delay |
|---|---|---|---|
| TAE | strong | 100% | 0 |
| TAE | mild | 13% | 4 |
| TAE | label | 0% | - |
| TAE | null | 7% | 2 |
| BBSD | strong | 100% | 1 |
| BBSD | mild | 27% | 3 |
| BBSD | label | 63% | 2 |
| BBSD | null | 0% | - |
