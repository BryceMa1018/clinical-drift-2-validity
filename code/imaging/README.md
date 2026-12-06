# The radiography arm

A pipeline rather than a script list: each numbered file is one stage, and the manuscript cites a
handful of them. Stages are idempotent and write into `outputs/`, `cache/` and `figures/` in the
original working tree; here they write beside the code.

## Split preparation

| script | does |
|---|---|
| `prepare/01_make_splits.py` | builds the train/control/test manifests from the NIH metadata |
| `prepare/02_materialize.py` | turns the raw archives into the 32,000 split images |

## Model and representations

| script | does |
|---|---|
| `01_build_cache.py` | caches the images as tensors |
| `02_train_classifier.py` | trains the frozen DenseNet/ResNet classifier |
| `04_export_vectors.py` | exports predictions and pooled embeddings |
| `07_train_probe.py` | fits the linear probe used as the primary scorer |
| `15_extract_imagenet.py` | ImageNet-pretrained features, for the sensitivity arm |
| `16_export_imagenet_vectors.py` | writes `data/imaging/vectors_in.npz` |

## Drift experiments, in the order the paper reports them

| script | exhibit |
|---|---|
| `09_complementarity.py` | which representation sees which drift family |
| `12_dose_response.py` | the acquisition gamma ladder |
| `19_temporal_drift.py` | temporal drift within the cohort |
| `26_label_dose.py` | label-prior shifts |
| `29_sample_size.py` | how many images a monitor needs |
| `30_c2st_baseline.py` | a classifier two-sample test as a competing monitor |
| `38_drift_harm.py` | distance against harm, within a drift family |
| `39_cross_site_harm.py` | the CheXpert cross-site comparison |
| `44_bootstrap_auroc.py` | patient-level paired bootstrap for every harm estimate |
| `45_prior_shift_metrics.py` | AUROC against AUPRC under prior shift |
| `57_spc_theory_and_k.py` | the analytic against empirical CUSUM limit, and the allowance $k$ |
| `70_performative.py` | the simulated performative deployment used by paper 2 |
| `71_performative_figure.py` | its figure |

## Shared

`drift_lib.py` holds the MMD statistic, the CUSUM wrapper and the evaluation helpers used by
everything above. `50_make_figures.py` assembles the manuscript figures.

## Paths

The pipeline was written against a working tree where `raw/`, `analysis/` and `nih_drift/` sat side
by side. Here the raw archives and the materialised images are outside the repository, under
`external/`; adjust the three constants at the top of `drift_lib.py` if you relocate them.

## Note

The numbered files were written as an exploration and then kept, so a few are diagnostic rather
than load-bearing (`17_diagnose_fpr.py`, `55_threshold_check.py`, `56_k_floor.py`). The table above
lists the ones that produce a number in the paper.
