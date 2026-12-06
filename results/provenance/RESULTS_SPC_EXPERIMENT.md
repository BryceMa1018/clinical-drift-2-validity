# Independent experiment: analytic CUSUM limits and k sensitivity

## A. Analytic limit vs bootstrap percentile

| channel | alpha (per obs) | implied P(alarm) over 10 windows | h analytic | FPR achieved |
|---|---|---|---|---|
| TAE | 0.050 | 40.1% | 1.737 | 48.20% |
| TAE | 0.010 | 9.6% | 3.089 | 9.22% |
| TAE | 0.001 | 1.0% | 4.928 | 0.55% |
| BBSD | 0.050 | 40.1% | 2.000 | 37.08% |
| BBSD | 0.010 | 9.6% | 3.511 | 7.95% |
| BBSD | 0.001 | 1.0% | 5.870 | 0.92% |

| channel | source | h | FPR achieved |
|---|---|---|---|
| TAE | bootstrap q99 (n_boot=5000) | 4.870 | 0.62% |
| BBSD | bootstrap q99 (n_boot=5000) | 6.167 | 0.62% |

## B. k sensitivity (alarm rate over 30 replications)

| channel | k | acquisition | label prior 25% |
|---|---|---|---|
| TAE | 0.25 | 90% | 53% |
| TAE | 0.50 | 90% | 57% |
| TAE | 1.00 | 87% | 53% |
| BBSD | 0.25 | 53% | 100% |
| BBSD | 0.50 | 47% | 100% |
| BBSD | 1.00 | 37% | 100% |
