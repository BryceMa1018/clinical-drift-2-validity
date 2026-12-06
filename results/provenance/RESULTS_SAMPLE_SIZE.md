# Sample-size sensitivity (leakage-free arm, shadow-calibrated)

30 repeats, reference 1500, shadow 1500, q99

| configuration | images | TAE: acq / label / FPR | BBSD: acq / label / FPR |
|---|---|---|---|
| 150 x 10 (1500 img) | 1500 | 93% / 77% / 0% | 50% / 100% / 3% |
| 150 x 5  (750 img) | 750 | 73% / 40% / 0% | 30% / 77% / 0% |
| 150 x 3  (450 img) | 450 | 33% / 0% / 3% | 13% / 10% / 0% |
| 300 x 5  (1500 img, coarse) | 1500 | 100% / 73% / 0% | 67% / 100% / 7% |
| 100 x 15 (1500 img, fine) | 1500 | 77% / 30% / 0% | 33% / 97% / 7% |
| 75  x 20 (1500 img, finest) | 1500 | 63% / 40% / 0% | 30% / 97% / 7% |
