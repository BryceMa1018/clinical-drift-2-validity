# Reproducing Detecting drift is not detecting harm

Each row is a script, what it produces, and roughly how long it takes on a laptop.

| script | produces | time |
|---|---|---|
| `code/analysis/run_injection.py` | the twenty re-scored perturbations | 5 min |
| `code/analysis/run_natural.py` | the three calendar eras | 15 min |
| `code/analysis/run_quadratic.py` | linear against quadratic feature maps | 3 min |
| `code/analysis/run_sequential.py` | the sequential monitoring experiment | 8 min |
| `code/analysis/run_samplesize.py` | how many patients a monitor needs | 20 min |
| `code/analysis/run_robustness.py` | window and coverage exponent | 4 min |
| `code/analysis/make_combined.py` | merge both arms into the joint tables | 1 min |
| `code/analysis/figures_combined.py` | the five manuscript figures | 1 min |
| `code/analysis/make_graphical_abstract.py` | the graphical abstract | 5 s |
| `code/analysis/make_supplement.py` | the seventeen supplement tables | 1 min |

All scripts write to `code/analysis/out/`; the curated tables the manuscript
cites were copied into `results/tables/`.

Run `python verify_data.py` first: it reports which inputs are present.
