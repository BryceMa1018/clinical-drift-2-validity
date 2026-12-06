# Detecting drift is not detecting harm: a trajectory-level study in sepsis prediction

*Draft v0.2 — 2026-11-20. This file is the prose source. The typeset version is
[`paper/main.pdf`](paper/main.pdf) (18 pages, 18 tables, 7 figures), built from
`paper/main.tex` with two `pdflatex` passes. Every table and figure is generated from
`analysis/out/*.csv` by `analysis/make_report.py` and `analysis/figures_paper.py`.*

---

## Abstract

Distribution-shift monitors for clinical prediction models are usually validated by
showing that they fire on data the model handles badly. That validation is circular: the
same statistic is used to define the shift and to certify the alarm. We study the problem
on a real deployment artefact — a frozen temporal convolutional network trained on
2008–2013 admissions and applied unchanged to 2014–2016, 2017–2019 and 2020–2022 in
MIMIC-IV — and we separate three things that the literature routinely conflates: whether a
monitor fires, how far the population has moved, and whether the model has actually got
worse.

We monitor four channels that keep progressively less of the temporal structure: static
summaries of the first day, the full 52-variable trajectory, the model's 128-dimensional
penultimate representation, and the scalar risk trajectory. All four are tested with the
same kernel two-sample test on functions in $L^2_w([0,T^*])$, with patient-level
permutation. Our findings are:

1. The drift is real and it hurts (Table 4). AUROC falls from 0.844 to 0.792 (2017–19) and
   0.786 (2020–22), both intervals excluding zero at the patient level.
2. Every channel detects it, none of them grades it (Table 5, Figure 2). The monitor
   distance doubles between the two target eras while the AUROC change is flat.
3. Half of the AUPRC collapse is prevalence, not discrimination (Table 9). The prevalence
   share of the log AUPRC ratio is 45–49%; reporting AUPRC alone roughly doubles the
   apparent damage.
4. The unit of inference decides whether the test is valid at all (Table 15). On a true
   null, patient-level permutation gives 5% false alarms, admission-level 7%, and treating
   each patient-hour as independent gives 100%.
5. Injection separates detection from harm in both directions (Tables 10–13, Figure 6).
   Two independent families produce graded damage; every channel detects both from the
   mildest level with probability 1.00, so detection is saturated and uninformative about
   severity. A unit error that wipes out 84% of the temperature values is flagged by the
   static channel in 100% of draws and costs $0.0004$ AUROC. Two shifts with almost
   identical distance differ in harm by a factor of 288.
6. Detection probability is a property of the analysis (Tables 16–17, Figure 7). Pooled
   over 800 admissions per side the natural drift is detected with probability 1.00; the
   same drift monitored prospectively as 100-admission CUSUM batches is caught in 8–14% of
   streams.
7. Whether a detected shift counts as harm depends on the metric (Table 14). A six-hour
   charting delay moves AUROC by $-0.021$ $[-0.063, +0.023]$, an interval containing zero,
   while AUPRC falls by $-0.163$ $[-0.198, -0.117]$ on the same data. All four channels
   detect it in 100% of draws.

The practical consequence is that a drift monitor's distance cannot be used as a proxy for
model degradation, that reported detection rates are only interpretable alongside the
sample size and aggregation they were computed at, and that the metric a monitoring report
quotes can decide whether an alarm means anything at all.

---

## 1. Introduction

A deployed clinical prediction model is a fixed function of a moving population. The
standard defence is to monitor the input distribution and to alarm when it moves. The
literature on this is large and mostly optimistic: covariate-shift detectors are evaluated
by their ability to separate a "shifted" from an "unshifted" sample, and the shifted sample
is usually constructed by the authors.

This creates a silent circularity. If the shift is defined by a difference the statistic
can see, then any statistic that sees the difference is validated, and the correlation
between "the statistic moved" and "the model got worse" is never estimated — because the
model's performance is never measured on the shifted sample, or is measured on a sample
that was constructed to be hard.

Our companion study makes this point for chest radiographs, where the shift is an
acquisition parameter that can be varied on a ladder. Clinical time series pose three
problems that imaging does not, and that we address here:

**The object is a function, not a vector.** A patient contributes an irregularly sampled
trajectory of 52 variables over up to 168 hours, and different patients are observed for
different lengths of time. Padding everything to the longest stay, or to a fixed window,
silently invents data and changes the null distribution.

**The unit of inference is not the row.** A patient contributes hundreds of correlated
hourly rows. Treating them as independent samples is the single most common error in
applied drift detection and, as we show, it produces a 100% false-alarm rate on data drawn
from a single distribution.

**The shift has a temporal direction.** Drift arrives over calendar time, and within a stay
the model's information accumulates. A monitor can therefore be moved by either axis, and
the two are confounded in the aggregate.

We study all three on a real model, with real drift, in a public database.

### Contributions

- A trajectory kernel two-sample test for clinical time series that (i) is characteristic on
  the space of $L^2$ functions, (ii) handles unequal observation windows without padding,
  and (iii) admits an exact permutation test at the patient level.
- A four-channel monitoring ladder that separates "how much temporal structure the monitor
  keeps" from "how much of the model the monitor watches", and evidence that the two
  orderings disagree.
- A controlled injection protocol with graded damage ladders in two independent families,
  showing that the monitor distance is not monotone in harm across shift families, with a
  concrete pair of shifts that are equidistant and differ in harm by 288×.
- A demonstration that the inference unit, not the statistic, can determine validity.
- A prospective sequential evaluation showing that the pooled detection rate is an artefact
  of aggregation.
- A demonstration that AUROC and AUPRC can disagree about whether the same detected shift is
  harmful at all.

---

## 2. Related work

### 2.1 Two-sample testing as a monitoring primitive

The maximum mean discrepancy [@gretton2012] is the default choice when a monitor must be a
genuine test rather than a heuristic. It is consistent against any alternative, it has a
closed-form unbiased estimator, and its null distribution can be obtained exactly by
permutation. Its weakness is equally well known: the statistic scales with the geometry of
the chosen kernel, so a raw MMD² is not comparable across kernels, cohorts or sample sizes,
and the median heuristic is only a heuristic.

Classifier two-sample tests [@lopezpaz2017] trade the kernel for a discriminative model.
They are often more powerful in high dimensions, but their null requires sample splitting
and their output is a classifier accuracy, which is no more interpretable as "how far" than
MMD² is.

Neither family says anything about a downstream predictor. That is the gap this paper
addresses, and it is a gap in *interpretation*, not in testing.

### 2.2 Drift monitoring in clinical prediction

The dominant practice in clinical deployment reports performance on a later period and
calls the difference drift. That conflates at least four things: prevalence change, case-mix
change, measurement or coding change, and genuine model degradation. Studies that do
separate them typically focus on one axis — label shift, or covariate shift — and rarely
measure all four on the same data [@finlayson2021; @subbaswamy2021].

Two methodological points recur. First, the inferential unit is almost always ignored:
reviews of deployed models rarely state whether the reported interval accounts for repeated
measurements within a patient. Second, the monitored object is usually an aggregate
(univariate summaries or an overall score) rather than the longitudinal structure the model
actually consumes.

### 2.3 Functional and longitudinal data

Kernel two-sample tests for Hilbert-valued observations are established, including
characteristic kernels on function spaces and consistency results for the associated MMD
[@wynne2020]. Our contribution is not the test but its deployment as a monitoring primitive
with an explicit channel ladder, an unequal-length convention, and a patient-level null.

The alternative — flatten each stay onto a fixed grid and test the resulting vectors — is
the common practical shortcut. It is not wrong, and on a fixed window it is numerically very
close to the trajectory kernel (§5.7). What it loses is the ability to handle ragged
observation without inventing data, which is the subject of Appendix A.

### 2.4 Sequential change detection

CUSUM [@page1954] and its variants are the standard tools when the question is "when",
rather than "whether", a stream changed. Applying them to a learned representation is the
natural bridge between a two-sample monitor and a deployment alarm, and the recent
literature on monitoring deployed models is largely a sequence of such bridges
[@sculley2015; @gama2014].

We use a deliberately plain CUSUM on batch statistics. The point of §9 is not to propose a
better detector but to show that the *aggregation* it performs changes the detection rate by
an order of magnitude, holding the shift fixed.

### 2.5 Metrics under shift

AUROC is invariant to any monotone transformation of the scores and is therefore blind to
calibration-in-the-large, which is exactly what many real shifts disturb. AUPRC is not, and
it also depends on prevalence. The decomposition AUPRC = lift × prevalence is elementary but
rarely reported alongside a drift claim, and §6.5 and §7.7 show that omitting it can invert
the conclusion.

---

## 3. Data

MIMIC-IV [@johnson2023], 8,000 patients / 9,976 stays / 568,767 hourly rows, delivered with
a frozen model and a role assignment that we did not choose. Table 1 summarises the cohorts
and the model's performance on each.

**Table 1. Cohorts and frozen-model performance.** *Evaluable* hours are those for which the
label is defined; 24 stays contribute none. The scores are uncalibrated by construction:
mean predicted risk is 4–6× the observed prevalence.

| role | era | stays | hourly rows | evaluable hours | positives | prevalence | AUROC | AUPRC | lift | mean predicted risk |
|---|---|---|---|---|---|---|---|---|---|---|
| control | 2014–2016 | 1,783 | 98,821 | 60,311 | 2,113 | 0.0350 | 0.8440 | 0.2877 | 8.213 | 0.2163 |
| test1 | 2017–2019 | 1,446 | 89,516 | 60,259 | 1,339 | 0.0222 | 0.7920 | 0.1051 | 4.729 | 0.1863 |
| test2 | 2020–2022 | 1,351 | 89,379 | 63,243 | 1,155 | 0.0183 | 0.7857 | 0.0758 | 4.153 | 0.1644 |

The 52 dynamic variables are vital signs, laboratory values and scores; 37 static fields
include age, comorbidity flags and admission type.

**A note on missingness.** 84% of the dynamic cells in the raw table are empty, because
laboratory values are measured a few times per stay and charted sparsely. This is a
property of the data, not a defect, and it constrains what a monitor can see: any
laboratory-channel perturbation acts on a small fraction of cells, and the ones that do move
the model are the ones that disturb *missingness* rather than values (§7.2).

---

## 4. Model

A variable-length causal temporal convolutional network [@bai2018]: 541,569 parameters,
hidden width 128, three residual blocks with kernel 5 and dilations 1/2/4, receptive field
57 hours. Trained on 4,000 patients from 2008–2013 with a weighted BCE objective.

We did not train the model and we do not tune it. We verified that we can reproduce the
delivered scores from the raw features: maximum absolute difference $2.3\times10^{-4}$ over
2,358 rows, correlation $0.99999997$. Section 7 re-scores perturbed inputs through the same
frozen path, so the injected arm and the natural arm share one scoring implementation.

Because the scores are uncalibrated we report AUROC and lift (AUPRC divided by prevalence)
as discrimination measures, and we treat calibration-in-the-large as out of scope — with the
one exception discussed in §7.7, where that omission turns out to matter.

---

## 5. Monitoring framework

### 5.1 The object

Patient $i$ is observed at hours $t_{i1}<\dots<t_{in_i}$ with values
$Z_i(t_{ij})\in\mathbb{R}^{52}$. We represent the patient by the piecewise-linear
interpolation $f_i:[0,T^*]\to\mathbb{R}^{52}$, with $T^*=24$ hours and the endpoints held
constant outside the observed range.

### 5.2 The kernel

$$k(f,g)=\exp\!\left(-\frac{\lVert f-g\rVert^2_{L^2_w([0,T^*])}}{2\sigma^2}\right),
\qquad
\lVert h\rVert^2_{L^2_w}=\int_0^{T^*} w(t)\,\lVert h(t)\rVert^2\,dt .$$

$k$ is positive definite on $L^2_w$ and the associated MMD is characteristic
[@wynne2020], so the test is consistent against any alternative that differs in
distribution. The bandwidth $\sigma$ is the median heuristic computed once on the pooled
cohort and then held fixed; recomputing it per permutation would invalidate the test.

### 5.3 The weights

$$w(t)\;\propto\;\mathrm{cov}(t)^{4},\qquad \mathrm{cov}(t)=\frac{1}{n}\sum_i
\mathbf{1}\{t\le \max_j t_{ij}\}.$$

$\mathrm{cov}(t)$ is the fraction of patients still under observation at $t$, raised to the
fourth power to concentrate the comparison on the part of the stay that most patients
actually reach. Padding every stay to the maximum length is the alternative, and the
simulation study in our companion work shows that it is not neutral: on a
length-of-stay-only null, padding produces a 57.5% false-alarm rate where the coverage
weight gives 0.025. That figure comes from synthetic trajectories, not from the cohort
analysed here, and we report it as a design justification rather than as a result of this
study (Appendix A).

### 5.4 The test

The statistic is the unbiased $U$-statistic estimator of $\mathrm{MMD}^2$, and the null
distribution is obtained by permuting **patients**, not rows. Because the kernel is computed
on patient-level trajectories, a permutation moves whole patients between groups and the
test is exact for any $\alpha$ under exchangeability.

### 5.5 The four channels

Table 2 and Figure 1 define the ladder. All four channels use the same kernel and the same
test; only the object differs. C0 is the static control that the monitoring literature
usually deploys, included so that the comparison stays within one framework.

**Table 2. The four monitoring channels.**

| channel | object | keeps |
|---|---|---|
| C0 static | mean / min / max of the 52 variables over the first 24 h | level only |
| C1 dynamic | the 52-variable trajectory | full temporal structure |
| C2 hidden | the 128-d penultimate representation | the model's own temporal structure |
| C3 output | the scalar risk trajectory | the decision layer only |

![Figure 1](figures/fig_channels.svg)

**Figure 1. The monitoring ladder.** One patient is one sample: a ragged trajectory over 52
variables, interpolated on $[0,T^*]$ and compared across cohorts. The four channels differ
only in what is handed to the kernel.

### 5.6 Localisation

To ask *which* variables and *which* part of the stay moved, we use a step-down max-$T$
procedure over the 52 marginal tests (and over four hour bands), controlling the
family-wise error rate.

### 5.7 Implementation note

On a fixed window with a common bandwidth, the $L^2$ kernel is numerically the same as
flattening the window and applying an RBF kernel. The differences that matter are the
handling of unequal lengths and the coverage weighting, not the functional form. We do not
claim a power advantage for the trajectory kernel, and we report robustness to the window
and to the coverage exponent explicitly (Table 18).

### 5.8 Choice of feature map, and a negative result

The kernel acts on a feature map $T$ applied pointwise along the trajectory. $T=\mathrm{id}$
gives the linear map used everywhere above; $T(f)=(f_cf_d)_{c\le d}$ gives the quadratic
map, which is the only one that can see a change in the *co-movement* of two channels when
both marginals are held fixed. Our simulation work found the quadratic map necessary for
such a decoupling scenario, so we tested it on the real cohort rather than asserting the
choice.

The 52 dynamic channels are reduced to 12 standardised principal components (50% of the
variance) to make the 78 cross-products affordable. Eight draws of 600 admissions per side
(Table 3).

**Table 3. Detection rate by feature map.** 12 standardised principal components of the
dynamic channel; 8 draws of 600 admissions per side; $p\le0.05$.

| shift | linear | quadratic | both |
|---|---|---|---|
| natural 2017–19 | **0.88** | 0.12 | 0.00 |
| GCS default 50% | **1.00** | 0.38 | 1.00 |
| 35% vital noise | 1.00 | 1.00 | 1.00 |
| true null | 0.00 | 0.00 | 0.00 |

The quadratic map is never better and is much worse wherever it matters. The reason is
sample-theoretic rather than conceptual: the drift in this cohort is first order (levels and
shapes move), and 78 cross-product features spread a fixed amount of signal over a much
larger space, so the same $n$ buys less power. On the noise shift, where the signal is
strong and isotropic, all three maps saturate.

We therefore use the linear map throughout. The quadratic arm remains the right tool for a
cohort whose drift is a genuine dependence change; this one is not, and we would rather
report the test than the assertion.

---

## 6. Natural temporal drift

### 6.1 The model gets worse, and the drop is significant

**Table 4. AUROC change against the 2014–16 reference.** Patient-level bootstrap, 400
resamples, unpaired.

| target | AUROC | change | 95% CI |
|---|---|---|---|
| 2017–2019 | 0.7920 | $-0.0523$ | $[-0.0906,\,-0.0166]$ |
| 2020–2022 | 0.7857 | $-0.0582$ | $[-0.0934,\,-0.0216]$ |

Both intervals exclude zero. This is the anchor for everything that follows: the drift in
this cohort is not benign, so any monitor that fires here is firing on something real.

### 6.2 Every channel detects it

**Table 5. Monitor distance and detection by target era.** Median over 8 independent
800-vs-800 draws; the bracketed number is the fraction of draws with $p\le0.05$.

| target | C0 static | C1 dynamic | C2 hidden | C3 output |
|---|---|---|---|---|
| 2017–2019 | 0.00120 (1.00) | 0.00096 (1.00) | 0.00025 (0.13) | 0.00537 (1.00) |
| 2020–2022 | 0.00247 (1.00) | 0.00170 (1.00) | 0.00097 (0.88) | 0.01948 (1.00) |

![Figure 2](figures/fig_era.svg)

**Figure 2. Monitor distance by target era.** Bars are MMD² against the 2014–16 reference.
The output channel moves most; the hidden representation barely moves at all.

Three observations.

First, the static channel — the cheapest possible monitor — performs as well as any other.
Keeping the temporal structure does not improve detection on this drift.

Second, the hidden representation is the *least* sensitive channel. The model's internal
features are more stable across eras than its inputs and its outputs. We read this as the
network having learned a representation that is partly era-invariant, which is good for the
model and unhelpful for a monitor built on top of it.

Third, the distance roughly doubles between the two target eras while the AUROC change is
flat ($-0.052$ versus $-0.058$). A monitor calibrated on 2017–19 would therefore rank
2020–22 as a much larger shift and expect much more damage. It is not there.

### 6.3 Localisation

**Table 6. Per-variable contribution to the 2017–19 drift.** Step-down max-$T$ over 52
marginal tests, 400 permutations. Family-wise global $p=0.0224$.

| variable | MMD² | $p$ | $p_{\text{adj}}$ |
|---|---|---|---|
| potassium | 0.00585 | 0.0075 | **0.0224** |
| sodium | 0.00569 | 0.0025 | **0.0224** |
| mean arterial pressure | 0.00322 | 0.0025 | 0.140 |
| ALT | 0.00301 | 0.0150 | 0.177 |
| ALP | 0.00291 | 0.0125 | 0.190 |
| bicarbonate | 0.00258 | 0.0125 | 0.274 |

![Figure 3](figures/fig_variables.svg)

**Figure 3. Which variables moved.** The ten largest per-variable MMD². Red marks the two
that survive family-wise correction.

Two variables survive, and they are both electrolytes. The next four are a liver panel and
a haemodynamic summary. This is not the signature of an instrument or coding change; it is
consistent with a change in which patients are admitted and how they are worked up.

**Table 7. Hour-band contribution to the same drift.**

| band | 0–6 h | 6–12 h | 12–18 h | 18–24 h |
|---|---|---|---|---|
| MMD² | 0.00069 | 0.00091 | 0.00131 | 0.00163 |
| $p_{\text{adj}}$ | 0.0175 | 0.0150 | 0.0050 | 0.0050 |

### 6.4 Temporal alignment

The distance increases with time in the stay (Table 7). Does the harm?

**Table 8. Distance and harm by hour band.** Distances are the median over 20 independent
800-vs-800 draws with the 2.5–97.5 percentile range; harm is computed once on the full era
frames. The last column is the fraction of draws in which that band had the largest
distance.

| band | distance (median [95% range]) | $\Delta$AUROC | share of draws with peak distance |
|---|---|---|---|
| 0–6 h | 0.00045 [0.00014, 0.00070] | $-0.081$ | 0% |
| 6–12 h | 0.00095 [0.00068, 0.00154] | $-0.031$ | 0% |
| 12–18 h | 0.00120 [0.00085, 0.00197] | $+0.040$ | 5% |
| 18–24 h | 0.00143 [0.00107, 0.00235] | $-0.104$ | **95%** |

![Figure 4](figures/fig_alignment.svg)

**Figure 4. Distance and harm along the stay.** The lower panel is the monitor distance
(median and 90% range over 20 draws); the upper panel is the AUROC change on the full era
frames. Both peak in 18–24 h, but the harm is not monotone.

The distance peak and the harm peak coincide in 18 of 20 draws. But the harm is not
monotone: the *second* largest loss sits in the first six hours, where the distance is
smallest. So "the monitor points at the right hour" is true at the peak and false in
general, and we report the distribution rather than the single draw for exactly this
reason.

### 6.5 The AUPRC collapse is half prevalence

**Table 9. Decomposition of the AUPRC change.** AUPRC = lift × prevalence. The shares are
the contributions of each factor to the log ratio.

| target | AUPRC | prevalence | lift | prevalence share | lift share |
|---|---|---|---|---|---|
| 2017–2019 | 0.2877 → 0.1051 | 0.0350 → 0.0222 | 8.21 → 4.73 | 45.2% | 54.8% |
| 2020–2022 | 0.2877 → 0.0758 | 0.0350 → 0.0183 | 8.21 → 4.15 | 48.9% | 51.1% |

Roughly half of the collapse in the log ratio is the population getting healthier, and half
is the model getting worse at ranking. A monitoring report that quotes AUPRC alone
attributes all of it to the model.

---

## 7. Controlled injections

### 7.1 Design

The control era is split by subject into two halves, R1 and R2. For each injected shift:

- **monitor**: $\mathrm{MMD}(R1, \text{shift}(R2))$ — disjoint patients, exact permutation;
- **harm**: AUROC on R2 versus AUROC on $\text{shift}(R2)$ — paired, same patients.

Every shift is re-scored through the frozen preprocessing and the frozen network, so the
two quantities are measured on identical data. Because the harm is estimated on the whole
second half (901 admissions, 29,595 evaluable hours) the AUROC interval is as tight as the
cohort allows; the monitor is then evaluated on 20 independent 500-vs-500 draws to obtain a
detection rate with a Wilson interval.

### 7.2 Which perturbations hurt?

We probed twenty distinct perturbations across four rounds. Eighteen were survived:
temperature in Fahrenheit, weight in pounds, a 1.5× creatinine or lactate offset, a 20 mmHg
bias on mean arterial pressure, every laboratory lost, SBP/DBP swapped, heart rate +30,
vitals held at their per-stay median, a three- or six-hour charting delay, per-variable
permutations that preserve each marginal, and 100% multiplicative noise.

Two mechanisms produced a detectable loss, and both work by overwriting *missing* entries
as well as observed ones — the mechanism that matters is the missingness channel, not the
value.

**Table 10. The two damaging families.**

| family | mechanism | $\Delta$AUROC | $\Delta$AUPRC |
|---|---|---|---|
| GCS default | GCS charted as 3 for a share of admissions | $-0.034$ to $-0.115$ | $-0.07$ to $-0.21$ |
| combination | GCS = 3 and urine output = 0 for every admission | $-0.106$ $[-0.170, -0.057]$ | $-0.192$ $[-0.235, -0.144]$ |

The two families are mechanically independent (one perturbs a neurological score, the other
also zeroes a fluid output) and they cover a similar range of damage, which lets the
distance-versus-harm comparison in §7.5 rest on more than a single point.

### 7.3 A graded damage ladder

**Table 11. The GCS damage ladder.** A rising share of admissions has GCS charted as the
default value 3. Because this overwrites missing entries it also disturbs the missingness
channel. Prevalence is constant by construction.

| share of admissions | $\Delta$AUROC | 95% CI | AUPRC |
|---|---|---|---|
| 0% | 0.000 | $[-0.042,\,+0.037]$ | 0.346 |
| 25% | $-0.034$ | $[-0.075,\,+0.009]$ | 0.274 |
| 50% | $-0.078$ | $[-0.124,\,-0.026]$ | 0.244 |
| 75% | $-0.093$ | $[-0.148,\,-0.044]$ | 0.183 |
| 100% | $-0.115$ | $[-0.179,\,-0.068]$ | 0.134 |

![Figure 5](figures/fig_ladder.svg)

**Figure 5. The GCS ladder.** Top: AUROC change with its paired interval. Bottom: the
monitor distance. Within this one family both rise monotonically — which is exactly the
behaviour that fails across families (Figure 6).

Monotone, and significant from the 50% level. Note that the AUPRC fall here is *entirely*
discrimination, the opposite of §6.5: the same metric moves for opposite reasons under two
different shifts.

### 7.4 Detection saturates

**Table 12. Detection rate by shift and channel.** 20 draws per shift, 500 admissions per
side; a draw counts if $p\le0.05$.

| shift | C0 static | C1 dynamic | C2 hidden | C3 output |
|---|---|---|---|---|
| GCS 25% | 1.00 | 1.00 | 1.00 | 1.00 |
| GCS 50% | 1.00 | 1.00 | 1.00 | 1.00 |
| GCS 100% | 1.00 | 1.00 | 1.00 | 1.00 |
| combination | 1.00 | 1.00 | 1.00 | 1.00 |
| temperature → °F | 1.00 | 1.00 | 0.75 | 0.00 |
| charting delay 6 h | 1.00 | 1.00 | 1.00 | 1.00 |
| time index +3 h | 0.00 | 0.90 | 1.00 | 1.00 |
| all laboratories missing | 1.00 | 1.00 | 1.00 | 1.00 |
| 10% vital noise | 1.00 | 0.25 | 1.00 | 0.05 |
| label prior (half the positives removed) | 0.00 | 0.00 | 0.10 | 0.15 |

The monitor is **saturated**: it detects the mildest harmful level with probability 1.00 and
keeps detecting at every larger level. The detection rate therefore carries no information
about how much damage has occurred. This is a stronger statement than "detection is not
graded" — the grading information is absent, not merely noisy.

### 7.5 Distance does not rank harm

**Table 13. Three shifts with very different (distance, harm) orderings.**

| shift | C1 dynamic MMD² | $\Delta$AUROC |
|---|---|---|
| all laboratories missing | **0.150** | $-0.015$ |
| GCS 100% | **0.033** | **$-0.115$** |
| temperature → °F | **0.0297** | **$-0.0004$** |

![Figure 6](figures/fig_scatter.svg)

**Figure 6. Distance versus harm for every injected shift.** Filled markers are the two
damaging families, open markers everything else. Across families the monitor distance is
uninformative; within the GCS family (the filled points on the left) it is monotone.

Two comparisons carry the argument.

*All laboratories missing* moves the monitor nine times further than *GCS 100%* and costs
one eighth of the AUROC.

*Temperature in Fahrenheit* and *GCS 100%* have almost the same distance (0.0297 versus
0.0333) and differ in harm by a factor of 288.

Across families the monitor distance is uninformative about the model. Within the GCS family
it is monotone, because the family is one-dimensional. This is exactly the failure mode that
a validation study built on a single shift family cannot see.

### 7.6 The channels disagree

On the temperature unit error, the static channel fires in 100% of draws and the output
channel never fires — because the model does not use temperature much, while the summary
statistics do. On the time-index shift, the static channel is blind and the dynamic and
output channels are unanimous, with an AUROC change of exactly zero.

The channel that fires first therefore depends on the shift family, not on the severity.
A monitoring dashboard that shows four lights will show a different pattern for a harmless
change than for a harmful one, but not in a way that supports a decision.

### 7.7 The metric decides whether it is harm

**Table 14. One shift, two verdicts.** A six-hour charting delay: the value recorded at hour
$t$ is really the value from $t-6$. Same admissions, same labels, same scores.

| quantity | baseline | after the delay | change | 95% CI |
|---|---|---|---|---|
| AUROC | 0.8478 | 0.8263 | $-0.021$ | $[-0.063,\,+0.023]$ |
| AUPRC | 0.3456 | 0.1825 | $-0.163$ | $[-0.198,\,-0.117]$ |
| prevalence | 0.0365 | 0.0365 | 0 | — |
| detection (all four channels) | — | — | 1.00 | — |

Prevalence is identical by construction. AUROC says the model is unchanged. AUPRC says it
has lost 47% of its precision.

Both are correct, and they answer different questions. AUROC is invariant to any monotone
transformation of the scores; the delay compresses the score distribution downward, which
leaves the global ranking intact but degrades the precision-recall trade-off near the top —
exactly the region a deployment operates in for an event with 3.7% prevalence.

The consequence for monitoring is uncomfortable. A drift report that quotes one number has
already made a judgement about whether the alarm matters, and that judgement is usually
implicit. We return to this in §10.

---

## 8. The unit of inference

**Table 15. False-alarm rate on a true null.** 40 random subject-level splits of the control
era; both halves come from the same distribution, so every rejection is a false alarm.

| analysis | false-alarm rate at $\alpha=0.05$ |
|---|---|
| patient-level permutation | 0.05 |
| admission-level permutation | 0.07 |
| every patient-hour treated as independent | **1.00** |

The row-level test rejects in every single run. With 60,000 hourly rows carrying roughly
2,000 positives, the effective sample size is two orders of magnitude smaller than the row
count, and the test's nominal level is meaningless.

Admission-level permutation is nearly correct here only because most patients contribute one
admission; in cohorts with frequent readmission it would inherit the same problem.

Size calibration at the patient level, on true nulls: static 0.04 and dynamic 0.03 over 100
splits; output 0.034 (Wilson $[0.021, 0.054]$) over 500 splits. A 100-split estimate of 0.11
for the output channel was Monte Carlo noise, which is itself a caution about calibration
studies with few replications.

---

## 9. Sequential monitoring and sample size

### 9.1 Design

MIMIC dates are shifted per subject, so there is no usable within-era chronology. We
therefore construct the change point: a stream of 100-admission batches is drawn from the
control era up to a known batch and from a different population afterwards. A CUSUM
[@page1954] is run on the batch statistics, with the threshold calibrated on a control-only
shadow stream to a 5% per-stream false-alarm rate.

**Table 16. Sequential detection.** Threshold calibrated on a control-only shadow stream;
*delay* is the number of batches after the change point until the first alarm, out of seven
post-change batches.

| stream | channel | false alarms | detection rate | median delay | 90th pct delay |
|---|---|---|---|---|---|
| control → control | static | 0.033 | 0.053 | 3 | 6.5 |
| control → control | dynamic | 0.043 | 0.083 | 3 | 6.0 |
| control → 2017–19 | static | 0.073 | 0.087 | 2 | 6.5 |
| control → 2017–19 | dynamic | 0.053 | 0.083 | 4 | 7.0 |
| control → 2017–19 | output | 0.060 | 0.137 | 3 | 6.0 |

The false-alarm rate is at its nominal level. The detection rate is 8–14% within seven
post-change batches.

### 9.2 Sample size, not shift size, sets the detection rate

**Table 17. Detection rate versus admissions per side.** 20 draws, dynamic channel,
$p\le0.05$ against a fixed 200-subject control reference.

| shift | 100 | 200 | 300 | 500 |
|---|---|---|---|---|
| GCS 50% ($-0.078$ AUROC) | 1.00 | 1.00 | 1.00 | 1.00 |
| 35% vital noise | 0.15 | 0.50 | 0.70 | 1.00 |
| temperature → °F | 1.00 | 1.00 | 1.00 | 1.00 |
| true null | 0.00 | 0.00 | 0.05 | 0.00 |

![Figure 7](figures/fig_samplesize.svg)

**Figure 7. Detection rate against sample size.** A shift worth 0.078 AUROC is caught at
every sample size; a weaker one needs several hundred admissions per side; the true null
stays at its nominal level throughout.

The same natural drift that a pooled 800-vs-800 test detects with probability 1.00 is caught
by a prospective 100-admission monitor in under a fifth of streams. Nothing about the
statistic changed; only the amount of data aggregated into one comparison did.

This has a direct consequence for how drift papers should be read. A reported detection rate
is a function of the sample size, the aggregation window and the monitor's threshold. Quoting
"100% detection" without those is not a property of the monitor.

---

## 10. Discussion

**The monitor distance is not a proxy for model quality.** This is the headline, and it is
not a small effect. Two shifts at the same distance differ in harm by two orders of
magnitude; a shift nine times further away is eight times less harmful. The reason is
mechanical: a two-sample test measures whether the *marginal* distribution of the monitored
object has moved. A model is degraded when the *conditional* relationship it learned stops
holding. Those are different objects, and no amount of kernel choice makes them the same.

**Keeping more temporal structure does not buy detection, and it costs interpretability.**
The static summary is as sensitive as the full trajectory on the natural drift and *more*
sensitive on several injections. The hidden representation is systematically the least
sensitive channel. If the goal is early warning, the cheapest channel wins; if the goal is
explanation, the trajectory channel is the only one that localises to a variable and an
hour.

**The inference unit is a validity problem, not a power problem.** Row-level permutation
does not reduce power; it inverts the test. This is worth stating loudly because the
practice is common and the fix is trivial.

**Prevalence and discrimination must be separated.** Half of the AUPRC collapse here is the
population getting healthier. In a monitoring report that means AUPRC alarms partly measure
admission policy.

**The metric is a modelling choice, and monitoring reports hide it.** Section 7.7 is the
uncomfortable one. The same shift, on the same admissions, with the same scores, is either
harmless or a 47% loss of precision depending on whether the report quotes AUROC or AUPRC.
Neither number is wrong: AUROC asks whether the model can rank at all, AUPRC asks how it
behaves near the operating point of a 3.7%-prevalence deployment. A drift-monitoring paper
that reports "no significant performance change" has usually reported the former without
saying so, and the latter is what a clinician experiences.

We do not have a resolution to offer beyond exposure. But it does suggest that a monitoring
report should carry both numbers, should state the prevalence, and should avoid the phrase
"the model is fine" on the strength of a single rank statistic.

**What a monitor can honestly deliver.** Not "the model is worse", but "the population the
model sees has moved in this direction, in these variables, at this hour". That is a
hypothesis generator, and pairing it with a periodic re-evaluation of the model on recent
labels is the only way to close the loop. The injection results suggest a concrete protocol:
when a monitor fires, the next step is to *measure* the model on the new batch, not to
extrapolate from the distance.

---

## 11. Limitations

- **One site, one model, one outcome.** MIMIC-IV is a single health system; the era
  comparison substitutes for a cross-site comparison and cannot separate calendar time from
  coding-practice change. The frozen model is one architecture trained once.
- **The natural drift is confounded.** Prevalence falls by half between eras, so the AUROC
  and AUPRC changes mix case-mix with model degradation. We decompose AUPRC but not AUROC;
  a matched-prevalence reweighting would be the right next step.
- **Most injections were survived.** Eighteen of twenty distinct perturbations did not move
  AUROC outside its interval, several of them severely (a whole laboratory block, a per-stay
  vital flatline, 100% noise, a 20 mmHg pressure bias, a six-hour charting delay). Two
  damaging mechanisms remain a small basis for the cross-family comparison in §7.5, even
  though both replicate across levels and channels.
- **The sequential evaluation is synthetic in its timing.** The change point is imposed, not
  observed, because MIMIC dates are shifted. Detection delays are therefore statements about
  the accrual of evidence, not about calendar months.
- **Permutation counts and draw counts.** Era-level detection uses 400 permutations and 8
  draws; the injection arm uses 20 draws per shift; the sequential arm uses 300 calibration
  streams and 300 evaluation streams. Detection rates below 100% carry wide intervals.
- **Scores are uncalibrated**, so nothing here speaks to calibration drift as such. §7.7 is
  the closest we come: an AUPRC collapse at fixed prevalence with a flat AUROC is a
  score-distribution effect that a proper calibration analysis would characterise.
- **The quadratic arm is tested at 12 components, not 52.** That reduction is forced by
  cost, and it is possible that a dependence change lives in the components we discarded.
  The negative result in §5.8 is therefore about this cohort at this budget, not about the
  quadratic map in general.

---

## 12. Reproducibility

```
analysis/data.py                loading, cohort construction, label-blind imputation
analysis/scoring.py             frozen model: delivered scores or re-scoring of perturbed inputs
analysis/channels.py            the four channels and the shared test wrapper
analysis/metrics.py             AUROC / AUPRC / lift, patient-level bootstrap, prevalence split
analysis/run_natural.py         sections A-H (era drift, localisation, alignment, size, prevalence)
analysis/run_injection.py       section I: replicated injections and the damage ladder
analysis/run_injection_extra.py two additional damaging families and the AUPRC intervals
analysis/scatter_pass.py        monitor distances for the injection panel
analysis/run_sequential.py      sequential CUSUM
analysis/run_samplesize.py      detection rate versus sample size
analysis/run_quadratic.py       feature-map comparison
analysis/run_robustness.py      window and coverage robustness, both target eras
analysis/probe_harm.py          the four probe rounds that selected the damage families
analysis/probe_harm2.py
analysis/probe_harm3.py
analysis/probe_harm4.py
analysis/make_report.py         RESULTS_sepsis.md and the report figures
analysis/figures_paper.py       every figure in this draft
```

Every table and figure in this draft is produced by one of those scripts from a CSV in
`analysis/out/`. Model re-scoring reproduces the delivered scores to $2.3\times10^{-4}$.

---

## Appendix A. Why the coverage weight

Padding every trajectory to the longest observed stay makes the tail of the window a
comparison between the few patients still admitted and the many who have been discharged.
In the simulation study of our companion work, a null built on length of stay alone gives a
57.5% false-alarm rate under padding and 0.025 under the $\mathrm{cov}(t)^4$ weight. The
weight is not a tuning knob for power — it is what makes the null correct. We have not
re-run that null on the present cohort, so the number should be read as a design
justification, not as a measurement from MIMIC.

## Appendix B. Robustness

**Table 18. Robustness of the natural-drift distance to the window and the coverage
exponent.** One 600-vs-600 draw per era; the parenthesised value is the ratio to the
`window=24` configuration.

| configuration | 2017–19 | 2020–22 |
|---|---|---|
| $T^*=12$ h | 0.00089 (0.68×) | 0.00124 (0.87×) |
| $T^*=24$ h | 0.00132 (1.00×) | 0.00143 (1.00×) |
| $T^*=48$ h | 0.00148 (1.12×) | 0.00154 (1.08×) |
| coverage exponent 0 | 0.00140 (1.06×) | 0.00148 (1.03×) |
| coverage exponent 2 | 0.00136 (1.03×) | 0.00145 (1.01×) |
| coverage exponent 4 | 0.00132 (1.00×) | 0.00143 (1.00×) |

The absolute MMD² depends on the draw, because the bandwidth is estimated on the pooled
sample; the pattern does not. Shortening the window removes signal (0.68× at 12 h), and the
coverage exponent changes the statistic by less than 10%. Neither changes any conclusion.
