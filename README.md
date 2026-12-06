# Detecting drift is not detecting harm

Code, results and manuscript. Includes the 11-page supplement.

**Target.** Journal of Biomedical Informatics. Submitted. 20 pages plus an 11-page supplement.

## What the paper shows

* The most distant acquisition transform is 24 times further from the reference than the cross-site shift and costs a sixth as much: 0.009 AUROC against 0.128.
* In sepsis, two shifts of almost identical distance (0.0297 and 0.0333) differ in harm by a factor of 288.
* Every shift costing more than 0.005 AUROC is detected with probability 1.00, while shifts costing nothing are detected anywhere from 0% to 100% depending on family.
* The map from distance to harm depends on four things the monitor cannot see: which shift moved, which sample is inferred over, how much was pooled, and which metric defines harm.

## What is in this repository

| `manuscript/` | main.tex, main.pdf, supplement.tex, supplement.pdf |
| `code/analysis/` | the sepsis arm and the analysis package |
| `code/imaging/` | the radiography arm, numbered in pipeline order |
| `data/` | documentation, split lists and the SQL; no patient data |
| `results/tables/` | the tables the manuscript and supplement cite |
| `results/figures/` | the five manuscript figures and the graphical abstract |

## What is not in this repository

**No patient data.** Every dataset behind this paper is either credentialed or released under a
data use agreement, and none of it can be redistributed here. The frozen model, the derived
delivery table and the preprocessing statistics are also derived from that data and are excluded.
`data/README.md` says exactly what is needed, where to get it, and where to put it. The SQL that
builds the extract is in `data/sql/`.

The aggregate result tables in `results/` carry every number the paper reports, so the numbers can
be checked without the data even though the pipeline cannot be re-run without it.

## Reproducing

With the data in place as `data/README.md` describes:

```bash
python verify_data.py                 # reports what is present and what is missing
python code/analysis/run_injection.py      # the twenty re-scored perturbations
python code/analysis/run_natural.py      # the three calendar eras
python code/analysis/run_quadratic.py      # linear against quadratic feature maps
python code/analysis/run_sequential.py      # the sequential monitoring experiment
python code/analysis/run_samplesize.py      # how many patients a monitor needs
python code/analysis/run_robustness.py      # window and coverage exponent
python code/analysis/make_combined.py      # merge both arms into the joint tables
python code/analysis/figures_combined.py      # the five manuscript figures
python code/analysis/make_graphical_abstract.py      # the graphical abstract
python code/analysis/make_supplement.py      # the seventeen supplement tables
```

See `REPRODUCING.md` for the map from each table and figure to the script and inputs that produce
it.

## Licence

Code is released under the MIT licence (`LICENSE`). The manuscript, the figures and the tables are
copyright the author; cite the paper if you use them. The underlying datasets keep their own terms
and are not covered by this repository's licence.

## Citation

See `CITATION.cff`.
