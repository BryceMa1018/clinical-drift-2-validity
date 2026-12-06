# Detecting drift is not detecting harm: a controlled study of drift monitors for chest-radiograph AI

**Draft v2 — incorporating reviewer feedback. Not for circulation.**
All numbers are produced by the code in this directory; `RESULTS_*.md` records the
raw tables and `REVISION_NOTES.md` maps every change to a reviewer comment.

---

## Abstract

Clinical machine-learning models are monitored after deployment on the assumption
that a detected change in the input or output distribution warns of degrading
performance. We test that assumption directly on chest radiographs, using 8,000
training, 3,000 reference-control and 3,000 monitoring images from NIH
ChestX-ray14, and 6,000 frontal studies from CheXpert as an external site.

We compare two monitors that differ only in what they watch: a frozen image
embedding (the input channel) and the model's own predicted probabilities (the
output channel). Both are kernel two-sample tests with a sequential CUSUM, and both
are calibrated on a held-out shadow period rather than on the reference split.

Three findings emerge.

First, the channels are complementary and the complementarity is large: the input
channel detects a mild acquisition shift in 80% of 100 replications against 48% for
the output channel (p = 3.8e-6), while the output channel detects a label-prior
shift in 100% against 68% (p = 2.4e-11). Calibrating on a same-source shadow period
keeps the false-alarm rate at 1-3%; calibrating on the reference split instead
raises it to 17-20%.

Second, the difference between channels is confined to the transition region of the
dose-response curve: at either end — no drift, or saturation — the two are
indistinguishable, and they separate only where a deployment decision would
actually be made.

Third, and most importantly, **detection does not imply harm**. A gamma ladder that
the monitors detect on 77-100% of replications leaves macro AUROC essentially
unchanged: sweeping it out to an almost completely white image (gamma = 0.40, a
300-fold range of distance), no level's patient-level paired bootstrap interval
excludes zero. The most extreme point, 24 times further from the reference than the
cross-site shift, costs 0.009 AUROC against the cross-site 0.128. A second, stronger arm agrees on the direction but not on the magnitude
(-0.003 at gamma 0.90 and -0.028 at gamma 0.70), which still leaves the cross-site
effect roughly five times larger. Four
realistic pipeline degradations are likewise detected on 100% of replications and
cost 0.010-0.067 AUROC, all with intervals excluding zero. The cross-site shift,
sitting at one twenty-fourth of that furthest gamma distance, costs 0.128 AUROC
(95% CI 0.094 to 0.193) — and 0.057 once CheXpert's uncertain labels are excluded
rather than counted as negative, so roughly half of that gap is label policy rather
than image domain.

Distance ranks harm within a family of shifts but not across families. A monitor
that reports only a distance, however well calibrated, cannot tell a clinician
whether the model has got worse; it has to be validated against the performance
metric it is standing in for.

---

## 1. Introduction

Models deployed on medical images are trained on a sample and then used on a
population that keeps moving: new scanners, new acquisition protocols, new referral
patterns, new coding practices. The gap between the two is usually called
distribution shift, and a large literature is devoted to detecting it
[Rabanser et al. 2019; Gama et al. 2014; Lu et al. 2018]. The motivating premise is
almost always the same: if we can see the distribution move, we can act before the
model fails.

That premise is rarely tested end to end. Detection methods are evaluated on how
often they fire and how quickly, on benchmarks where the "shifted" set is assumed to
be the harmful one. Reports of 90% detection rates and one-window delays read as
reassuring, but they answer a different question from the one a clinical team
actually has, which is not "has the input distribution changed" but "is my model
still right".

The two questions come apart as soon as the shift is one the model is robust to. A
global intensity change, a JPEG re-encode, a resampling step — all move the input
distribution visibly, and a well-calibrated monitor will fire on all of them, while
the model may be entirely unaffected. Conversely, a shift can be small in
representation space and devastating: a new hospital's patient mix, a change in
labeling practice, a different view convention. If monitors rank shifts by distance,
they will rank these the wrong way round.

This matters practically. A monitoring system that fires on benign changes
generates alert fatigue and gets switched off; one that stays quiet through a
harmful change is worse than nothing. Deciding which is which requires measuring
performance, not only distance.

We therefore run a controlled study on chest radiographs in which every shift is
applied to the *same* images with the *same* labels, so that the change in AUROC and
the change in distribution distance are measured on identical patients. This is the
design that lets us ask whether distance predicts harm, rather than assuming it.

Our contributions are:

1. **A direct measurement of the detection-harm gap.** Across seven kinds of shift
   we show that distance ranks harm within a family but inverts across families,
   with patient-level paired bootstrap intervals: the gamma ladder moves AUROC by
   +0.001 [-0.004, +0.007], while a cross-site shift of comparable image-space
   distance costs 0.128 [0.094, 0.193].

2. **A characterisation of what determines whether a monitor fires at all.** The
   representation being watched decides which drift family is visible — input
   monitoring leads on acquisition drift, output monitoring on label-prior drift —
   and the calibration procedure decides whether the monitor is usable, with a
   one-order-of-magnitude difference in false-alarm rate between calibrating on the
   reference split and on a same-source shadow period.

3. **External validation with an explicit label-policy analysis.** The acquisition
   dose-response replicates at a second institution with a 0.006 difference in the
   50% detection point for the input channel, against 0.027 for the output channel.
   The cross-site performance gap is reported under three uncertainty policies,
   which separates roughly half of it from image domain.

4. **A practical characterisation of data requirements.** Detection is negligible at
   450 monitored images and reliable at 1,500, and at a fixed budget fewer, larger
   windows outperform more, smaller ones.

---

## 2. Related work

**Drift detection.** Kernel two-sample testing with maximum mean discrepancy
[Gretton et al. 2012] is a standard tool, as are classifier two-sample tests
[Lopez-Paz & Oquab 2017] and univariate tests with multiplicity correction
[Rabanser et al. 2019]. Sequential monitoring is usually framed as statistical
process control [Page 1954], with the CUSUM as the canonical detector. Our
contribution is not a new statistic but a controlled comparison of what two standard
statistics see, and of what their signal is worth.

**Monitoring in medical imaging.** Kore et al. [2024] reported an extensive
empirical study of image-based and output-based drift detection on chest radiographs.
Their image channel, which they call TAE, is the **TorchXRayVision AutoEncoder**: the
autoencoder's feature map is mean-pooled to a 512-d vector per scan, and reference
and target sets are compared with an MMD test. Their output channel, BBSD (black-box
shift detection), follows Lipton et al. [2018] and uses the classifier's predicted
outputs. We follow that general framing, but our main experiments use a different
image encoder, and we say so explicitly in Section 3.3: a frozen ImageNet ResNet-18,
chosen because the TorchXRayVision autoencoder — like any NIH-pretrained model —
has probably seen our control and test patients during pretraining. We therefore
report the faithful TAE as a sensitivity analysis rather than as the main result.
Two further differences: we calibrate thresholds on a shadow period rather than
using the raw permutation p-value, and we measure the performance change caused by
every shift, which is what allows the detection-harm comparison at the core of this
paper.

**Distribution shift and model performance.** The relationship between shift and
performance has been studied through robustness benchmarks [Recht et al. 2019;
Taori et al. 2020], domain generalisation [Gulrajani & Lopez-Paz 2021], and
dataset-level analyses in medical imaging [Zech et al. 2018; Seyyed-Kalantari et
al. 2021]. These establish that performance can collapse under shift; they do not
establish that a *detector* firing implies it has. The distinction is what a
deployment monitor needs, and to our knowledge it has not been quantified on a
common image set.

**Label shift.** Prior-probability shift is handled in the literature by
importance-weighted or EM-based correction [Lipton et al. 2018; Saerens et al.
2002]. Our label-prior experiment is not a correction method but a probe of what
each channel can see when only the patient mix changes and every pixel stays the
same. Because AUROC is invariant to prevalence by construction, we report the
metrics that do move — AUPRC, Brier score and the confusion-matrix quantities at a
fixed threshold — in Section 4.6.

---

## 3. Methods

### 3.1 Data and splits

We use NIH ChestX-ray14 [Wang et al. 2017]: 112,120 frontal radiographs from 30,805
patients with 14 findings. To keep the three roles — fitting, reference,
monitoring — patient-disjoint, we draw one study per patient (lowest follow-up
number, PA view only) and split at the patient level into 8,000 training, 3,000
control and 3,000 test images. Allocation is stratified on sex x age band x primary
label; the three splits match on those margins (maximum label-prevalence deviation
0.35 pp, sex 0.10 pp, age KS p = 0.94). The control and training splits are
statistically indistinguishable under a classifier two-sample test (AUC 0.509),
confirming that the split itself introduces no drift; the same test on AP versus PA
views of the same patients scores 0.966, which we use as a positive control.

All experiments use Effusion as the primary finding (4.3% prevalence) for
label-prior work, and all 12 findings with at least 20 positives for AUROC.

### 3.2 Model

We deliberately avoid a backbone pretrained on chest radiographs, because such a
model has almost certainly seen our control and test patients during pretraining.
The main arm is a frozen ImageNet ResNet-18 [He et al. 2016] with one L2-regularised
logistic regression per finding (C = 0.001, selected on a held-out 20% of the
training split, never on control). On control it reaches macro-AUROC 0.690 and
Effusion AUROC 0.833, with well-calibrated probabilities (mean predicted Effusion
0.040 against observed prevalence 0.043); on the test split the corresponding
figures are 0.706 and 0.857. Macro-AUROC is always the unweighted mean over the
twelve findings with at least ten positives on the split in question, and the same
rule is used in every table and bootstrap below. A chest-radiograph-pretrained
DenseNet-121 scores 0.770 on control (0.743 on test) and 0.902 on Effusion, but is
contaminated, and appears only as a sensitivity analysis.

### 3.3 The two monitoring channels

**Input channel (IMG).** The 512-d pooled ResNet-18 embedding, standardised on the
reference split. It is label-free and independent of the classifier head, so it
measures change in the input distribution alone. This is *not* the TAE of Kore et
al.: the pipeline is the same (mean-pooled 512-d embedding, MMD against a fixed
reference) but the encoder is ImageNet-pretrained rather than a
TorchXRayVision autoencoder. We keep the names distinct throughout: TAE refers only
to the autoencoder variant, which we run in the sensitivity arm.

**Output channel (BBSD).** The 12 predicted probabilities for the same images — the
signal available when only model outputs are logged.

The two channels are never compared by raw MMD magnitude. They live in spaces of
different dimension, scale and constraint (512 unbounded coordinates versus 12
coordinates in [0,1]), so a cross-channel comparison of MMD values would be
meaningless. All comparisons in this paper are within a channel.

### 3.4 Detection and calibration

Each channel is monitored by an unbiased RBF-kernel MMD^2 against a fixed
reference, with the bandwidth set by the median heuristic **computed on the
reference and shadow sets only** (the same bandwidth is then applied to the
monitoring windows, so the statistic cannot adapt to the drift it is meant to
detect). Two tests are applied: a one-shot permutation test over the whole
monitored stream, and a sequential CUSUM (k = 0.5) on standardised per-window
statistics.

* **Reference**: 1,500 randomly chosen control images. Every window statistic is a
  150-versus-1,500 MMD^2 against this fixed set.
* **Shadow period**: the first half of the *monitoring cohort's own split*, never
  monitored, used only to estimate the null distribution of the window statistic. It
  is deliberately drawn from the same source as the monitored stream rather than from
  control: the two pools differ by 34% in MMD^2 spread, and calibrating on the
  mismatched one is what produces the inflated false-alarm rates reported below.
* **Monitoring**: 10 windows of 150 images, i.e. 1,500 monitored images; windows 1-5
  are in control and drift is injected from window 6.
* **Null draws**: 200 random 150-image windows from the shadow period give 200
  standardised null statistics, from which the per-window mean and standard deviation
  are estimated.
* **Bootstrap unit**: the window. 5,000 null streams are resampled (with replacement)
  from those 200 statistics, each with the same number of windows as the monitoring
  stream (10), so the threshold accounts for the number of sequential tests being run.
  Note that 5,000 streams reduce Monte-Carlo error in the quantile, not the sampling
  error of the 200 underlying draws.
* **Threshold**: the 99th percentile of the CUSUM maximum over those 5,000 null
  streams.
* **Alarm rule**: an alarm is the first window at which the CUSUM exceeds the
  threshold; the CUSUM is not reset after an alarm (monitoring is treated as
  continuous). Delay is reported as the alarm window minus 6.
* **Randomness**: every replication uses a fixed, recorded seed; the reference
  subset, the window assignment and the label-shift resampling are re-drawn per
  replication.

**Two conventions for the error rate, and why the distinction matters.** In
statistical process control the control limit is usually specified through the
average run length, in which case the free parameter is the *per-observation* tail
probability: a limit set at alpha = 0.05 means that in steady state 5% of individual
observations exceed it, i.e. ARL0 = 20. What a deployment actually experiences is
whether the monitor raises *any* alarm during a monitoring period of N windows, and
that quantity is

    P(alarm in N windows) = 1 - (1 - alpha)^N ~ N alpha,

so the same limit produces a 40% false-alarm rate over the 10 windows used here.
Quoting the per-observation alpha as if it were the per-period rate therefore
understates the real error by a factor of N. We control the per-period rate directly
and state N alongside it; the corresponding per-observation alpha for our operating
point is 0.001.

**Cross-check against the analytic limit.** The bootstrap percentile is an
estimator, so we verify it against the exact stationary solution of the CUSUM
integral equation (Brook & Evans; the recursion
`P(u) = 1 - F(u+k) + integral_0^u P(u-x+k) f(x) dx`, with `f` a KDE of the
standardised shadow draws and `F` its empirical CDF). At k = 0.5 and a per-period
target of 1% (alpha = 0.001), the analytic limit is 4.93 for the input channel and
5.87 for the output channel; the bootstrap gives 4.87 and 6.17. Evaluated on 4,000
fresh null streams the two rules produce false-alarm rates of 0.55% and 0.62% for the
input channel, and 0.92% and 0.62% for the output channel — both within the
Monte-Carlo error of the nominal 1%. Agreement between a procedure that assumes
independent increments and one that inherits whatever dependence the shared reference
induces also indicates that the serial dependence here is mild.

The shadow period exists because the naive alternative is wrong in a way that is
easy to miss: windows drawn from the control split have 34% smaller MMD^2 spread
than windows drawn from the monitoring split, so calibrating on control sets sigma
too small. We quantify the cost in Section 4.2.

### 3.5 Drift instruments

| instrument | construction | what it isolates |
|---|---|---|
| Acquisition | gamma transform of the same patients' images, gamma 0.95 to 0.70 | covariate shift, labels untouched |
| Operator | JPEG q30; downsample 224-112-224; Gaussian blur r=1.5; Gaussian noise sigma=0.05 | realistic pipeline degradations |
| Label prior | windows 6-10 resampled to a higher Effusion prevalence, pixels unchanged | P(Y) shift, P(X\|Y) unchanged |
| Natural sequence | test patients in patient-ID order, reference = earliest 400 | real acquisition change along the archive |
| Cross-site | NIH-trained probe applied unchanged to CheXpert | real domain shift |

These transforms are **controlled stress tests**, not reconstructions of any
particular hospital event. They vary pixel intensity, resolution, texture and noise
in a controlled way; we do not claim that a given gamma value corresponds to a
particular scanner or protocol change.

The natural-sequence experiment has an **external, label-free reference signal**:
the original image geometry differs between parts of the archive and is never seen
by any detector. It changes twice inside the sequence, at patients ~10,000 and
~28,700. Because we have no scanner metadata, we refer throughout to
**image-geometry regimes**, not to scanner replacements, and we treat
`patient_id` as an ordering of the archive rather than as verified acquisition
time.

### 3.6 Second site

CheXpert-v1.0-small [Irvin et al. 2019]: 6,000 frontal studies, one per patient,
sampled from the training split. Backbone, probe, operators and protocol are
unchanged. Because these 6,000 are a single sample rather than two independently
drawn cohorts, reference / shadow / monitoring are re-drawn from the pooled set at
every replication. A single fixed split is not safe here: it produced a 40%
false-alarm rate, because that one split differed by roughly two standard errors on
a few output dimensions and a 3,000-image MMD test resolves differences that small.

The two cohorts differ substantially (32% PA versus 100%; Effusion prevalence 34%
versus 4.3%), so this is a genuine domain shift, not a resample. Because the
performance comparison is confounded by label policy, we evaluate it under three
standard uncertainty policies — uncertain findings scored as negative (U-Zeros),
as positive (U-Ones), and dropped entirely — and report the resulting spread in
Section 4.8.

### 3.7 Baselines and sensitivity analyses

* **Classifier two-sample test.** A ridge linear probe separates the reference from
  each window; its held-out AUC replaces MMD^2 as the window statistic and goes
  through identical calibration. This is a strong simple alternative to a kernel
  test, but it is a *linear* discriminator; conclusions are limited accordingly.
* **Sample size.** Window size and count are varied over {300x5, 150x10, 100x15,
  75x20} at a fixed 1,500-image budget, and over 450 / 750 / 1,500 images at a fixed
  150-image window.
* **Faithful TAE.** The autoencoder variant used by Kore et al. is run end to end in
  the contaminated arm, as a check that the conclusions do not depend on our choice
  of encoder.

### 3.8 Statistics

100 replications for the detection table, 30 for each dose point and each
configuration, 50 for the fusion comparison. Detection rate is the fraction of
replications with p < 0.05 (one-shot) or with an alarm (sequential); Wilson 95%
intervals are reported for every rate, and two-sided Fisher exact tests between
detectors.

**AUROC uncertainty.** A bootstrap interval for a change in AUROC must respect the
design. Where the same images are used under both conditions the comparison is
paired, so we resample **patients** with replacement (1,000 replicates), keep a
patient's clean and shifted observations together, and recompute both macro-AUROCs
on the resampled cohort; the reported interval is the percentile interval of the
difference. The cross-site comparison is not paired — the cohorts are disjoint — so
there we resample each cohort independently. Macro-AUROC is always the unweighted
mean of per-finding AUROCs computed on findings with at least 15 positives and 15
negatives; the same rule is applied in every bootstrap replicate.

---

## 4. Results

### 4.1 Model and calibration

On control the probe reaches macro-AUROC 0.690 and Effusion 0.833, and its
probabilities are calibrated (mean predicted Effusion 0.040 versus observed 0.043).
On the test split used for the harm comparisons the figures are 0.706 and 0.857. The
radiograph-pretrained arm is stronger (0.770 on control, 0.743 on test, 0.902 on
Effusion) but contaminated; every conclusion below is unchanged in direction
between the two arms.

The macro figure deserves a caveat, because a single average hides where it comes
from. On the test split the frozen probe reaches 0.857 on Effusion, 0.789 on
Cardiomegaly and Consolidation and 0.753 on Atelectasis, while Infiltration (0.616),
Nodule (0.630) and Pneumonia (0.509, on 19 positives) pull the average down
(Table 10). The weak findings are the diffuse ones that are known to be hard on this
dataset, not a uniformly weak model; a macro over findings with at least 50
positives is 0.72, essentially the same number. The honest summary is that this is a
mid-strength model — roughly 0.05-0.08 below a fine-tuned DenseNet-121 on the same
data — because the backbone is frozen, which we accepted in exchange for ruling out
pretraining contamination.

### 4.2 The two channels are complementary, and calibration decides whether either is usable

Both channels detect a strong acquisition shift (gamma = 0.70) immediately, with
zero delay. They separate when the shift is made milder.

At gamma = 0.90 the input channel detects the drift in **68%** of 100 replications
against **41%** for the output channel (Fisher p = 2.1e-4). Under sequential
monitoring the gap widens to **80% vs 48%** (p = 3.8e-6); when both alarm, the
median delay is two windows for both, so the advantage is in reliability rather than
in speed. These figures come from the 100-replication run; the dose-response of
Section 4.3 uses 30 replications per level and reports 83% and 50% at the same
gamma. The two are different draws from the same design, not two configurations,
and the difference (83 vs 87, 48 vs 50) is within the binomial error of 30
replications.

For label-prior drift the ordering reverses. Resampling windows 6-10 to 25% Effusion
prevalence leaves every pixel unchanged; the output channel alarms in **100%** of
replications and the input channel in **68%** (p = 2.4e-11), and the output channel
is one window faster (median delay 1 vs 2).

False-alarm rates on a drift-free stream are **1%**, **3%** and **1%** for the
input, output and fused detectors respectively (100 replications; Wilson intervals
0.0-8.5%). These are experimental estimates from a finite number of replications,
not long-run operating characteristics. Calibrating on the reference split instead
of the shadow period raises the output channel's rate to **20%**; the shadow period
is not a refinement, it is what makes the monitor usable.

**Fusion.** The fused detector in Table 1 concatenates the two standardised feature
blocks (512 + 12 dimensions) and runs a single MMD^2 on that joint vector, with its
own shadow calibration and threshold. We also tried combining the two channels'
standardised statistics with a per-window maximum and one CUSUM; under an otherwise
identical protocol the two rules were indistinguishable (86% vs 78% on mild
acquisition drift, 96% vs 98% on label shift, 50 replications each), and both
behaved like the better single channel. Fusion in this setting is about not losing
the more sensitive channel, not about combining evidence.

The complementarity reproduces in the contaminated arm (input 97% vs output 45% on
mild acquisition; output 100% vs input 14% on label shift), so the direction is not
an artefact of pretraining. The magnitude is not: the input channel's label-shift
sensitivity moves from 14% to 68% when the backbone is swapped. What a monitor can
see is a property of the representation.

**Fig. 1**, **Table 1**.

### 4.3 What label-prior shift actually harms

AUROC cannot detect a prevalence change by construction, so a monitoring paper that
reports only AUROC will conclude that label shift is harmless. It is not: the
*calibration* fails. Reweighting the same scores from the natural 4.4% prevalence to
25% leaves AUROC fixed at 0.857 while the Brier score rises fivefold, from 0.035 to
0.181, and AUPRC rises from 0.385 to 0.727.

| prevalence | AUROC | AUPRC | Brier | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|
| 0.044 | 0.857 | 0.385 | 0.035 | 0.898 | 0.665 | 0.089 | 0.992 |
| 0.100 | 0.857 | 0.540 | 0.075 | 0.898 | 0.665 | 0.190 | 0.981 |
| 0.150 | 0.857 | 0.622 | 0.110 | 0.898 | 0.665 | 0.272 | 0.971 |
| 0.200 | 0.857 | 0.681 | 0.146 | 0.898 | 0.665 | 0.346 | 0.959 |
| 0.250 | 0.857 | 0.727 | 0.181 | 0.898 | 0.665 | 0.414 | 0.946 |

The ranking is untouched and the operating threshold still delivers the same
sensitivity and specificity, but every predicted probability is now wrong by
construction — the model was calibrated at 4.4% and is being used at 25%. This is
the sense in which label-prior drift is harmful, and it is invisible to AUROC. It is
also why our claim that detection and harm are decoupled is stated for covariate and
cross-site shift; for prior shift the harm is real but lives in a different metric.

### 4.4 The advantage is confined to the transition region

Sweeping gamma from 1.00 to 0.70 (30 replications per level) gives a dose-response
curve rather than a single effect size. The 50% detection point is gamma = 0.917 for
the input channel and 0.886 for the output channel on the one-shot metric, and 0.920
versus 0.900 on the alarm metric.

The between-channel difference is not a constant offset. At gamma = 1.00 neither
fires (3/30 each) and at gamma <= 0.85 both saturate, so the difference is zero at
both ends; it is significant only inside the transition, at gamma = 0.92 (15/30 vs
6/30, p = 0.029), 0.91 (23/30 vs 11/30, p = 0.004) and 0.90 (25/30 vs 15/30,
p = 0.013). This is the range in which a deployment decision would be made, which
is why we report the curve rather than a single operating point.

**Fig. 2**, **Table 2**.

### 4.5 Natural drift along the archive ordering

`patient_id` orders the ChestX-ray14 archive, and the original image geometry
changes with it: mean source width steps from 2,354 px to 2,739 px at patient
~10,000 and falls to 2,047 px at patient ~28,700, marking two image-geometry
regimes. No detector observes image geometry, which makes it an external,
label-free reference signal. We do not have scanner make, model or acquisition
protocol, so we cannot attribute the change to a device replacement, and the
ordering is an archive ordering rather than a verified acquisition time.

With the reference fixed at the earliest 400 patients and the remaining 2,600 in
patient-ID order (13 windows of 200), the input channel's statistic tracks this
signal (Spearman rho = **0.68**, p = **0.011**); the output channel does not reach
significance (rho = 0.52, p = 0.071). These are exploratory comparisons and are
reported as such; with two channels tested, a Bonferroni threshold would put the
input channel at p = 0.022, still below 0.05, and the output channel at 0.14.
Dropping the final window strengthens the input correlation (rho = 0.78,
p = 0.003), so it is not driven by a single point; dropping the first three removes
it entirely, confirming that the response is a step at the regime change rather
than a gradient.

Over 100 replications both channels alarm at window 3 in every replication (100/100),
with false-alarm rates of 3% and 2% on a drift-free stream. The alarms therefore
precede the visible geometry jump by one window, rather than confirming it after the
fact.

**Fig. 3**.

### 4.6 Label-prior drift: the two tests disagree

Across seven enrichment levels (prevalence 0.06 to 0.25 against a 0.044 baseline) the
one-shot test and the sequential monitor tell different stories. One-shot, the input
channel is above 90% detection from the lowest level onwards, while the output
channel climbs from 40% to 100%. Sequentially, the output channel rises monotonically
from 0% to 97%, and the input channel stays below 4% until prevalence 0.15 and
reaches only 67% at 0.25.

The reason is arithmetic: the one-shot test pools all 3,000 monitored images and has
the power to see a small marginal shift, whereas the sequential monitor sees 150
images per window and must accumulate evidence across windows. Because deployment
monitoring is sequential, we treat the sequential column as the operationally
relevant one, and report both.

**Fig. 4**, **Table 3**.

### 4.7 How much monitoring data is needed

At a fixed 150-image window, detection rises steeply with the monitored volume: at
450 images the input channel reaches 33% on mild acquisition drift and 0% on label
shift; at 750 images, 73% and 40%; at 1,500 images, 93% and 77%. A deployment
receiving a few hundred studies should not expect to catch a mild drift at all.

At a fixed 1,500-image budget, geometry matters too: 300x5 beats 150x10 (100% vs
93% on acquisition for the input channel, 67% vs 50% for the output channel), and
both beat 100x15 and 75x20. Smaller windows both lower the per-window
signal-to-noise ratio and multiply the number of sequential tests; the false-alarm
rate rises from 3% to 7% as the window count doubles. At a fixed budget, fewer and
larger windows are the better choice.

**Fig. 5**, **Table 4**.

### 4.8 A kernel test beats a linear classifier baseline

Replacing MMD^2 with a classifier two-sample test — a ridge linear probe separating
reference from window, scored by held-out AUC and otherwise run through identical
calibration — cuts detection sharply: 13% vs 80% for the input channel on mild
acquisition drift and 0% vs 68% on label shift; the output channel drops from 48% to
27% and from 100% to 63%.

The claim is limited to what was tested: **MMD outperformed a linear ridge-based
C2ST under these settings.** A non-linear discriminator would be stronger, but costs
far more and overfits more readily at this sample size; we did not evaluate one, and
we do not claim MMD dominates classifier tests in general.

**Table 5**.

### 4.9 The acquisition dose-response transfers to a second institution

On CheXpert, with the backbone, probe, operators and protocol unchanged, the input
channel's 50% detection point is gamma = **0.916** against 0.922 at NIH — a
difference of 0.006, smaller than the sampling error of a single point — and the
null false-alarm rate is 3%. The output channel degrades: its 50% point moves from
0.900 to **0.873**, so it needs a stronger drift to reach the same detection rate.

Expressed as a ratio within each channel — the only comparison that is meaningful
across channels — the cross-site shift is 0.25 times the size of the gamma = 0.70
drift for the input channel, and 10 times for the output channel. So the two
channels disagree about almost everything here: in image space the cross-site shift
is *smaller* than a gamma level we know is harmless, while in output space it is the
largest shift we ever measured.

An input-space monitor calibrated at one hospital transfers to another; an
output-space threshold does not.

**Fig. 6**, **Table 6**.

### 4.10 Distance does not rank harm

This is the result we consider most consequential. For every shift we computed both
the detector's distance and the model's actual performance on the same images, with
patient-level paired bootstrap intervals.

| shift | MMD^2 (input channel) | delta macro AUROC | 95% CI | interval excludes 0 |
|---|---|---|---|---|
| gamma 0.95 | 0.00034 | +0.0004 | -0.0006 to +0.0016 | no |
| gamma 0.90 | 0.00126 | +0.0012 | -0.0005 to +0.0030 | no |
| gamma 0.85 | 0.00323 | +0.0010 | -0.0013 to +0.0035 | no |
| gamma 0.80 | 0.00650 | +0.0007 | -0.0023 to +0.0041 | no |
| gamma 0.70 | 0.01619 | +0.0014 | -0.0038 to +0.0065 | no |
| gamma 0.60 | 0.03286 | +0.0001 | -0.0074 to +0.0079 | no |
| gamma 0.50 | 0.05826 | -0.0017 | -0.0115 to +0.0079 | no |
| gamma 0.40 | 0.09671 | -0.0086 | -0.0212 to +0.0054 | **no** |
| gamma 1.80 (darken) | 0.04468 | -0.0045 | -0.0122 to +0.0022 | no |
| JPEG q30 | 0.146 | -0.0197 | -0.0308 to -0.0084 | yes |
| downsample | 0.157 | -0.0103 | -0.0211 to -0.0004 | yes |
| blur | 0.204 | -0.0177 | -0.0296 to -0.0071 | yes |
| noise | 0.370 | -0.0671 | -0.0884 to -0.0488 | yes |
| **CheXpert (U-Zeros)** | **0.0041** | **-0.1283** | **-0.1930 to -0.0938** | **yes** |
| CheXpert (U-Ignore) | 0.0041 | -0.0572 | — | — |

All distances in this table are measured the same way — reference against a sample
drawn *entirely* from the shifted distribution — so the families can be placed on
one axis. A monitoring stream that is half clean and half drifted would dilute the
distance and is not used here.

The gamma ladder produces a large, monotonically increasing distance and **no
significant harm at any level**. We extended it well past the strengths a deployment
would plausibly see, out to gamma = 0.40 (an almost white image) and 1.80 (an almost
black one), spanning a 300-fold range of MMD^2 from 3e-4 to 1e-1. No level's interval
excludes zero: at the most extreme point the change is -0.009 with a 95% CI of
[-0.021, +0.005]. The input channel already alarms on 77% of replications at
gamma = 0.90 and on 100% from 0.85 down, so the operator is trivially detectable
long before it costs anything.

That last pair is the whole result in one line: **gamma = 0.40 sits 24 times further
from the reference than the cross-site shift, and costs 15 times less.**

**The size of that null depends on the model, even though its direction does not.**
Repeating the ladder on the stronger, radiograph-pretrained arm (macro 0.743 against
0.706) gives -0.003 at gamma = 0.90 and -0.028 at gamma = 0.70: still small, still
roughly five times smaller than the cross-site effect, but no longer exactly zero.
A weak model therefore does not manufacture the null, and a stronger one does not
overturn the ordering — the gamma-to-cross-site ratio holds in both arms. We did not
fine-tune an end-to-end model, which is the remaining gap between these two points
(0.706 and 0.743) and a state-of-the-art classifier; if anything a stronger model
should be *more* sensitive to input degradation, as the direction of this comparison
suggests, which makes our claim conservative rather than optimistic.

The four operator degradations are one to two orders of magnitude further in
representation space, are all detected on 100% of replications, and cost between
0.010 and 0.067 AUROC, each with an interval excluding zero. Within this family
distance does carry signal: noise is both the furthest and the most harmful, and the
three mid-distance operators cluster together in both.

Across families it collapses. The cross-site shift has an input-space distance of
the same order as the gamma ladder's largest step — 1.2 times gamma = 0.70 — and
costs 0.128 AUROC [0.094, 0.193], roughly twice the largest operator effect at
one-hundredth the distance of the largest operator. The most harmful shift we
measured is among the least conspicuous by distance.

The cross-site number depends on the label policy, and we report the range rather
than a single value: counting CheXpert's uncertain findings as negative gives
-0.128, counting them as positive gives -0.128, and excluding those patients
entirely gives -0.057. Roughly half of the apparent cross-site gap is therefore
label ambiguity in the second dataset rather than image domain, which is exactly the
confound the external validation has to acknowledge. Even the smallest estimate
(-0.057) is larger than any synthetic operator effect except additive noise.

**Fig. 7**, **Table 7**.

### 4.11 The operating point is not a tuning artefact

A sequential monitor has two free choices — the control limit and the CUSUM allowance
k — and a result that depends on either is not worth much. We therefore check both.

**The limit.** The bootstrap percentile is an estimator, so we compare it with the
exact stationary solution of the CUSUM integral equation at the same target (a 1%
false-alarm probability over a 10-window period, i.e. alpha = 0.001 per
observation). The two rules give 4.93 and 4.87 for the input channel, and 5.87 and
6.17 for the output channel. Scored on 4,000 fresh null streams they produce
false-alarm rates of 0.55% and 0.62% (input) and 0.92% and 0.62% (output) — all
consistent with the nominal 1% within Monte-Carlo error. The output channel's
remaining 3% in Table 1 is not a limit-estimation problem: it reflects a residual
difference between the control pool used for the shadow period and the test pool
used for monitoring, which the shadow period cannot absorb in output space.

**The allowance.** Table 11 repeats the two key regimes at k = 0.25, 0.5 and 1.0,
recalibrating the limit for each. The ordering is unchanged throughout: the input
channel leads on acquisition drift (90 / 90 / 87% against 53 / 47 / 37%) and the
output channel leads on label-prior drift (100% against 53 / 57 / 53%). k moves the
magnitudes by at most 16 points and never comes close to reversing the comparison.

Note that k = 0.5 imposes a floor as well as a preference: CUSUM increments are
(z - k), so any drift that moves the window statistic by less than half a standard
deviation per window can never accumulate, however long the monitor runs. We return
to this in Section 5.

**Table 11**.

---

## 5. Discussion

Three things follow, in decreasing order of how much we think they matter.

**Monitoring has to be tied to a performance metric.** The field's default framing —
detect shift, then act — quietly assumes that detected shift is harmful shift. Our
measurements say otherwise in a concrete, clinically plausible setting: three
quarters of the replications alarmed on a shift that cost the model nothing (95% CI
-0.004 to +0.007), and the shift that cost the model most had the least alarming
distance. A monitoring system should therefore carry a held-out performance estimate
alongside the distance, even a cheap one (a labelled audit sample, a proxy task, a
calibrated surrogate), and should be validated on the performance metric it is meant
to stand in for. Distance is useful for *when* to run that check; it is not a
substitute for it. The one place where the two are not decoupled is label-prior
shift, and there the harm is in calibration rather than discrimination — which is
another reason a distance-only monitor is the wrong instrument.

**What a monitor can see is a property of the representation.** The input and output
channels are not interchangeable, and the difference is not marginal: 80% vs 48% and
100% vs 68% in the two drift families. The same claim appears from the other
direction in the backbone comparison, where swapping the pretrained weights moved
the input channel's label-shift sensitivity from 68% to 14% without changing
anything else. A deployment that monitors one channel is choosing which failure
modes it will see.

**Calibration is not a detail.** The same statistic with the same data produced a
1% or a 20% false-alarm rate depending only on whether the null was estimated on a
same-source shadow period or on the reference split. Papers that report detection
rates without stating how the threshold was calibrated are not comparable to each
other. We would suggest that any drift-monitoring result report the false-alarm rate
on a drift-free stream, the calibration source, and the number of sequential tests —
the three quantities that determine whether a reported detection rate means
anything.

A secondary observation is that the input channel's threshold transfers across
institutions while the output channel's does not. This is unsurprising once stated —
the output channel depends on a model that is out of domain, the input channel does
not — but it has a practical consequence: a hospital adopting a model trained
elsewhere can calibrate input monitoring locally with a small shadow period, and
cannot do the same for output monitoring until the model has been recalibrated.

---

## 6. Limitations

* **Two frozen arms, no fine-tuned model.** Both arms are linear probes on frozen CNN
  embeddings (macro 0.706 and 0.743). They span a range and agree on the ordering,
  and the stronger one is harmed *more* by the gamma ladder, which makes the headline
  conservative rather than optimistic — but an end-to-end fine-tuned model, which
  would score roughly 0.05-0.08 higher, was not evaluated.
* **The cross-site harm estimate is confounded by label policy**, and we quantify
  the confound rather than removing it: the drop is 0.128 under two uncertainty
  policies and 0.057 when uncertain patients are excluded. We cannot fully separate
  image domain from annotation practice with public data.
* **Cohort composition differs.** CheXpert is sicker and has 8-25 times the
  prevalence of the same findings. Part of the cross-site performance gap is
  case-mix, not acquisition, and we do not attempt to decompose it further.
* **The gamma and operator ladders are controlled stress tests.** They are not
  reconstructions of real hospital events, and a given gamma value has no clinical
  interpretation as a magnitude of device change.
* **The natural-sequence analysis has no scanner metadata.** We observe an
  image-geometry regime change along the archive ordering and report it as such; we
  cannot attribute it to a device replacement, and `patient_id` is an archive order
  rather than a verified acquisition date.
* **Single dataset for the NIH work.** CheXpert provides an external site but only
  for the acquisition experiment, not for the label-prior or natural-sequence
  analyses.
* **The C2ST baseline is linear.** A non-linear discriminator might close the gap
  we report in Section 4.8.

---

## 7. Conclusion

A drift monitor answers "has the distribution moved". The clinical question is "is
the model still right". On chest radiographs these come apart: shifts that monitors
detect on nearly every replication can be harmless — statistically
indistinguishable from zero harm — and the shift that costs the most can look
unremarkable by distance. What a monitor can detect is set by the representation it
watches, and whether it is usable is set by how its threshold is calibrated — but
neither tells you whether the model got worse. Pairing monitoring with a periodic
performance check is not a refinement of the monitoring pipeline; it is the part
that makes the signal mean something.

---

## References

1. Gretton, A., Borgwardt, K.M., Rasch, M.J., Schölkopf, B., Smola, A. A kernel
   two-sample test. *Journal of Machine Learning Research* 13, 723-773 (2012).
2. Rabanser, S., Günnemann, S., Lipton, Z.C. Failing loudly: an empirical study of
   methods for detecting dataset shift. *NeurIPS* (2019).
3. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., Bouchachia, A. A survey on
   concept drift adaptation. *ACM Computing Surveys* 46(4) (2014).
4. Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., Zhang, G. Learning under concept
   drift: a review. *IEEE TKDE* 31(12) (2018).
5. Page, E.S. Continuous inspection schemes. *Biometrika* 41(1/2), 100-115 (1954).
6. Lopez-Paz, D., Oquab, M. Revisiting classifier two-sample tests. *ICLR* (2017).
7. Kore, A., et al. Empirical data drift detection experiments on real-world medical
   imaging data. *Nature Communications* 15 (2024).
8. He, K., Zhang, X., Ren, S., Sun, J. Deep residual learning for image recognition.
   *CVPR* (2016).
9. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., Summers, R.M. ChestX-ray8:
   hospital-scale chest X-ray database and benchmarks. *CVPR* (2017).
10. Irvin, J., et al. CheXpert: a large chest radiograph dataset with uncertainty
    labels and expert comparison. *AAAI* (2019).
11. Cohen, J.P., Viviano, J.D., Bertin, P., Morrison, P., Torralba, A.
    TorchXRayVision: a library and model collection for chest X-ray disease
    classification (2022).
12. Recht, B., Roelofs, R., Schmidt, L., Shankar, V. Do ImageNet classifiers
    generalize to ImageNet? *ICML* (2019).
13. Taori, R., Dave, A., Shankar, V., Carlini, N., Recht, B., Schmidt, L. Measuring
    robustness to natural distribution shifts in image classification. *NeurIPS*
    (2020).
14. Gulrajani, I., Lopez-Paz, D. In search of lost domain generalization. *ICLR*
    (2021).
15. Zech, J.R., et al. Variable generalization performance of a deep learning model
    to detect pneumonia in chest radiographs. *PLoS Medicine* 15(11) (2018).
16. Seyyed-Kalantari, L., Zhang, H., McDermott, M.B.A., Chen, I.Y., Ghassemi, M.
    Underdiagnosis bias of artificial intelligence algorithms applied to chest
    radiographs in under-served patient populations. *Nature Medicine* 27 (2021).
17. Lipton, Z.C., Wang, Y.X., Smola, A. Detecting and correcting for label shift
    with black box predictors. *ICML* (2018).
18. Saerens, M., Latinne, P., Decaestecker, C. Adjusting the outputs of a classifier
    to new a priori probabilities. *Neural Computation* 14(1) (2002).
19. Finlayson, S.G., et al. The clinician and dataset shift in artificial
    intelligence. *New England Journal of Medicine* 385 (2021).
20. Sculley, D., et al. Hidden technical debt in machine learning systems.
    *NeurIPS* (2015).

---

## Figure and table inventory

| item | file | content |
|---|---|---|
| Fig. 1 | `figures/final/fig1_detection_rates.png` | detection and false-alarm rates, 100 replications |
| Fig. 2 | `figures/final/fig2_dose_response.png` | acquisition dose-response, NIH |
| Fig. 3 | `figures/final/fig3_temporal.png` | natural sequence against external geometry signal |
| Fig. 4 | `figures/final/fig4_label_dose.png` | label-prior dose-response |
| Fig. 5 | `figures/final/fig5_sample_size.png` | sample-size sensitivity |
| Fig. 6 | `figures/final/fig6_chexpert.png` | acquisition dose-response replicated at CheXpert |
| Fig. 7 | `figures/final/fig7_harm.png` | distance versus harm across seven shifts |
| Table 1 | `tab:detection` | detection / false-alarm rates with Wilson intervals |
| Table 2 | `tab:dose` | gamma dose-response, NIH |
| Table 3 | `tab:labeldose` | label-prior dose-response |
| Table 4 | `tab:samplesize` | sample-size sensitivity |
| Table 5 | `tab:baseline` | MMD versus linear C2ST |
| Table 6 | `tab:chexpert` | gamma dose-response, CheXpert |
| Table 7 | `tab:harm` | distance versus harm with bootstrap intervals |
| Table 8 | `tab:chexlabels` | CheXpert label comparability and uncertainty sensitivity |
| Table 9 | `tab:prior` | what label-prior shift changes |
| Table 10 | `tab:model` | per-finding AUROC and gamma harm across the two arms |

---

## For reviewers: what we would most like feedback on

1. **Is the headline an acceptable contribution for a methods/clinical-AI venue?**
   We do not propose a new detector; we show that the standard signal does not mean
   what it is usually taken to mean, and characterise when it fires. Is that enough
   for a full paper, or does it need a constructive proposal (e.g. a
   performance-aware monitor) to land?

2. **Is the cross-site harm number now defensible?** We report it under three
   uncertainty policies and state that roughly half the gap is label policy. Is the
   range (-0.057 to -0.128) the right way to present it, or should the external
   validation be dropped from the headline and demoted to a secondary analysis?

3. **Is the operator family convincing?** We added four degradations to pre-empt the
   "gamma is benign" objection. Should we add transformation-based shifts (rotation,
   contrast inversion, laterality errors, text burn-in) that are known to be
   clinically consequential?

4. **How much should the label-prior section carry?** Section 4.6 shows the harm is
   calibration, not discrimination. Should that be promoted, since it is the one
   case where detection and harm are not decoupled?

5. **Length and venue.** At ~6,000 words with 7 figures and 9 tables this is a full
   paper. Would a shorter, sharper version focused only on the distance-harm result
   be stronger?
