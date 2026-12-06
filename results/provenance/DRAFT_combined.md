# Detecting drift is not detecting harm: evidence from chest radiography and sepsis prediction

> **Status.** The submission text is [`paper_jbi/main.tex`](paper_jbi/main.tex). It now has a
> longer introduction and background, a 40-entry verified bibliography, and numbered citations;
> this markdown file is kept for the longer prose in the results sections and for the
> supplementary plan. **Do not edit both** — edit the `.tex` for submission wording, and this
> file only if you want a plain-text copy.

*Draft v0.3 (combined) — 2026-11-23. Two arms, one argument. Every table and figure is
generated from `analysis/out/*.csv`; the sepsis arm lives in this repository, the imaging
arm in `D:\image_data_mjb\nih_drift`. `analysis/make_combined.py` joins them without
hand-transcription.*

---

## Abstract

**Background.** Clinical prediction models are monitored after deployment on the assumption
that a detected change in the input or the output distribution warns of degrading
performance. The assumption is rarely tested directly, because the same statistic is used to
define the shift and to certify the alarm.

**Objective.** To determine whether a drift statistic identifies model harm, and what the
mapping from one to the other depends on that the monitor cannot see.

**Methods.** Two real-data arms. In chest radiography we used 8,000 training, 3,000
reference and 3,000 monitoring images from NIH ChestX-ray14, a frozen ImageNet ResNet-18, a
ten-level acquisition transform, a label-prior shift, and 6,000 CheXpert studies as an
external site; drift could be dialled, so the dose–response curve could be measured. In
sepsis we used 8,000 patients and 568,767 hourly rows from MIMIC-IV, a frozen temporal
convolutional network, three calendar eras, and twenty controlled perturbations re-scored
through the frozen network; the drift was real, so the deployment setting could be measured.
Monitors were kernel two-sample tests on a static summary, the full trajectory, the model's
penultimate representation, or the risk trajectory, with patient-level permutation and
CUSUM thresholds calibrated on a disjoint shadow stream.

**Results.** Both arms separate detection from harm. The most distant acquisition shift, 24
times further than the cross-site shift, cost 0.009 macro AUROC (95% CI −0.021 to +0.005)
while the cross-site shift, at a twenty-fourth of the distance, cost more than ten times
that; in sepsis two shifts of almost identical distance (MMD² 0.0297 and 0.0333) differed in
harm by a factor of 288. Detection saturated: every shift that cost more than 0.005 AUROC
was detected with probability 1.00, and shifts that cost nothing were detected anywhere from
0% to 100% depending on family. The mapping depended on four arguments the monitor does not
observe: which shift moved (input channel 82% versus output 29% on acquisition; 69% versus
100% on label prior), which sample is inferred (per-patient-hour permutation gave a 100%
false-alarm rate on a true null against 5% at the patient level), how much was pooled
(pooled detection 100% against 8–14% for a prospective 100-admission monitor), and which
metric defines harm (a six-hour charting delay moved AUROC by −0.021, CI −0.063 to +0.023,
while AUPRC fell by −0.163, CI −0.198 to −0.117, at constant prevalence).

**Conclusions.** A drift statistic measures the population, not the model. Monitoring
reports should state the shift family, the inferential unit, the aggregation and the metric,
and should not translate a distance into an expectation of harm.

**Keywords.** distribution shift; model monitoring; kernel two-sample test; MIMIC-IV;
chest radiography; sequential analysis; evaluation methodology

---

## 1. Introduction

A deployed clinical prediction model is a fixed function of a moving population. The standard
defence is to monitor the distribution of its inputs or its outputs and to alarm when it
moves. The premise is that a monitor stands in for the measurement nobody can take
continuously — the model's performance on labelled data — because labels arrive late, rarely,
or never.

That premise has not been tested in the way premises are usually tested. The literature on
drift detection is large and methodologically sophisticated, but its validation protocol is
almost always the same: construct a shift, show that the statistic detects it, and declare
the monitor useful. The construction defines the target, so the test is circular. What is
never estimated is the quantity a deployment actually needs: given that the monitor fired,
how likely is it that the model has got worse?

This paper estimates that quantity directly, on two real modalities, by measuring the
monitor and the model on the same data.

### 1.1 The claim

We argue that the mapping from a drift statistic $D$ to model harm $H$ is not a function of
$D$ alone. It also depends on four arguments that the monitor never observes: **which shift
moved, which sample is being inferred over, how much data was pooled into the comparison, and
which metric defines "harm"**. We call these the four hidden arguments (Figure 1).

The claim is existential, not universal. To show that a proxy is invalid it is enough to
exhibit a case where the mapping fails; we exhibit four, and each is replicated in two
independent clinical modalities.

### 1.2 Contributions

- A statement of the monitoring assumption in a form that can be refuted, and four arguments
  it silently depends on (Section 3, Figure 1).
- A measurement instrument that makes the assumption testable on clinical time series, in
  which each of five design decisions is fixed not by preference but by a demonstrated
  failure mode of the naive alternative (Section 4, Figure 2).
- Two real-data arms that stress different parts of the problem: a controlled arm in chest
  radiography where the shift can be dialled, and an observational arm in sepsis prediction
  where the drift is real, longitudinal and clustered (Section 5).
- Evidence that distance does not identify harm in either modality (Section 6, Figure 3),
  that detection saturates (Figure 4), and that the four arguments each move the mapping
  (Section 7).
- A concrete reporting contract for drift monitors (Section 8).

We do not propose a better detector. We propose that the field's validation protocol is
inadequate and supply the instrument and the protocol to replace it.

---

## 2. Related work

**Two-sample testing as a monitoring primitive.** The maximum mean discrepancy
[@gretton2012] is the default choice when a monitor must be a genuine test rather than a
heuristic: it is consistent against any alternative, has a closed-form unbiased estimator,
and admits an exact permutation null. Its weakness is equally well known — the statistic
scales with the geometry of the kernel, so a raw MMD² is not comparable across kernels,
cohorts or sample sizes. Classifier two-sample tests [@lopezpaz2017] trade the kernel for a
discriminative model and are often more powerful in high dimensions, but their null requires
sample splitting and their output is an accuracy, which is no more interpretable as "how far"
than MMD² is. Neither family says anything about a downstream predictor.

**Drift monitoring in clinical prediction.** The dominant practice reports performance on a
later period and calls the difference drift, which conflates prevalence change, case-mix
change, measurement or coding change, and genuine degradation
[@finlayson2021; @subbaswamy2020]. Two methodological points recur: the inferential unit is
almost always unstated, and the monitored object is usually an aggregate rather than the
longitudinal structure the model consumes.

**Functional and longitudinal data.** Kernel two-sample tests for Hilbert-valued
observations are established, including characteristic kernels on function spaces and
consistency for the associated MMD [@wynne2022]. Our contribution is not the test but its
deployment as a monitoring primitive with an explicit channel ladder, an unequal-length
convention, and a patient-level null.

**Sequential change detection.** CUSUM [@page1954] and its variants answer "when" rather than
"whether"; applying them to a learned representation is the bridge between a two-sample
monitor and a deployment alarm [@sculley2015; @gama2014]. We use a deliberately plain CUSUM
so that what Section 7.3 varies is the aggregation, not the detector.

**Metrics under shift.** AUROC is invariant to monotone transformations of the scores and
therefore blind to calibration-in-the-large, which many real shifts disturb; AUPRC is not,
and it also depends on prevalence. The decomposition AUPRC = lift × prevalence is elementary
but is rarely reported alongside a drift claim, and Section 7.4 shows that omitting it can
invert the conclusion.

---

## 3. The monitoring assumption

### 3.1 The assumption, stated

Write $D\in\mathbb{R}_{\ge0}$ for a monitor statistic comparing a reference sample to a
monitoring sample, and $H\in\mathbb{R}$ for the change in a performance metric measured on
the same data. A monitoring report that says "drift detected, performance at risk" asserts,
at minimum, that $H$ is a monotone function of $D$ — or, more weakly, that $D$ ranks $H$.

### 3.2 What would refute it

The assumption fails if any of the following holds.

1. **Non-identification.** Two shifts with the same $D$ have very different $H$, or their
   order is inverted.
2. **Family dependence.** The map from $D$ to $H$ differs systematically between kinds of
   shift, so a distance threshold calibrated on one family is wrong on another.
3. **Analysis dependence.** The map depends on how the comparison was set up: the unit of
   inference, or the amount of data pooled.
4. **Criterion ambiguity.** $H$ is not well defined — the same shift is harmful under one
   performance metric and harmless under another.

Items 1–4 are exactly the four hidden arguments of Figure 1. Refuting item 4 is the most
damaging, because it attacks the right-hand side of the map: if "worse" is not defined, no
proxy can be validated.

### 3.3 Why this framing matters for practice

A monitor used as a proxy is a diagnostic test for model degradation. Diagnostic tests are
evaluated by sensitivity, specificity and the positive predictive value at the deployment
prevalence. The drift literature reports, in effect, the sensitivity on a hand-picked case
mix, and almost never the specificity on genuinely benign shifts. Section 6 supplies both.

![Figure 1](figures/figc_concept.svg)

**Figure 1. The monitoring assumption and its four hidden arguments.** A monitoring report
treats the statistic $D$ as a proxy for harm $H$. The mapping is in fact a function of four
further arguments that the monitor does not observe.

---

## 4. A measurement instrument

The claim of Section 3 can only be tested if $D$ and $H$ are measured on the same data, if
the null distribution of $D$ is correct, and if the alarm threshold means what it says. Each
of these is a place where the obvious implementation is wrong. Figure 2 lists the five
decisions; below we give the reason for each.

![Figure 2](figures/figc_instrument.svg)

**Figure 2. The instrument.** Five design decisions, the naive default at each, and what the
default breaks. Each failure mode was observed in our own runs, not hypothesised.

**4.1 The unit of inference.** Clinical time series are clustered: a patient contributes
hundreds of correlated rows. Permuting rows rather than patients treats the effective sample
size as 60,000 when it is closer to 2,000, and the nominal level becomes meaningless. In the
sepsis arm the row-level test rejected in **every one of 40 draws** from a single
distribution, against 5% at the patient level (Table S7). All tests here permute at the
patient level.

**4.2 The object.** A stay is observed for a variable number of hours. Padding every stay to
the longest observed length makes the tail of the window a comparison between the few
patients still admitted and the many who have been discharged, and the resulting null is not
the null of the observed data: on a length-of-stay-only null in our simulation study, padding
produces a 57.5% false-alarm rate where the coverage weight gives 0.025. We therefore
represent each patient as a piecewise-linear function $f_i:[0,T^*]\to\mathbb{R}^{p}$ and
compare functions in $L^2_w([0,T^*])$ with $w(t)\propto\mathrm{cov}(t)^4$, where
$\mathrm{cov}(t)$ is the fraction of patients still under observation at $t$.

**4.3 The statistic.** With a characteristic kernel
$k(f,g)=\exp(-\lVert f-g\rVert^2_{L^2_w}/2\sigma^2)$, the MMD is a consistent two-sample
statistic on the function space. The bandwidth $\sigma$ is the median heuristic computed once
on the pooled cohort and then held fixed; re-estimating it inside the permutation loop
destroys the exactness of the test.

**4.4 The threshold.** For a one-shot test, $\alpha$ suffices. For a stream, it does not: a
threshold that gives 5% per batch accumulates to near-certainty over a long stream. We
calibrate on a **disjoint shadow stream** to a target per-stream false-alarm rate, using the
**empirical quantile of the null**, not a Gaussian limit. In the imaging arm the analytic
limit set for $\alpha=0.05$ per observation implies a 40.1% alarm probability over ten
windows and delivered 48.2% in practice; the bootstrap quantile delivered 0.62% (Table S4).
In the sepsis arm, calibrating Phase-I windows from the reference set itself (the obvious
implementation) produced **10 of 10** windows alarming on a drift-free stream.

**4.5 The statistic's null is not Gaussian.** MMD² is an unbiased $U$-statistic and can be
negative; its null is right-skewed. A CUSUM built on a Gaussian assumption therefore uses the
wrong tail. Everything here uses empirical null quantiles.

**4.6 Localisation.** To ask which variable and which hour moved, we use a step-down max-$T$
procedure over the marginal tests, controlling the family-wise error rate. This is the one
capability the distance alone does not provide, and it is what makes a monitor's output
actionable.

---

## 5. Two arms

The two datasets are not two examples of the same experiment. They supply different leverage,
and neither alone supports the claim of Section 3 (Table 1).

**Table 1. The two arms and what each is for.**

|  | chest radiography | sepsis prediction |
|---|---|---|
| Data | NIH ChestX-ray14, 8,000 / 3,000 / 3,000; CheXpert 6,000 | MIMIC-IV, 8,000 patients, 568,767 hourly rows |
| Model | frozen ImageNet ResNet-18, macro AUROC 0.706 | frozen TCN, 541,569 parameters, AUROC 0.844 |
| Drift | dialled: ten-level gamma transform, label prior, cross-site | observed: three calendar eras, plus twenty injected perturbations |
| Controllability | high — the dose–response curve can be measured | low — the drift is whatever the decade did |
| Monitored object | a static vector (one image) | a ragged function (one stay) |
| Inferential unit | one image = one patient | one patient = many hours |
| Unique leverage | controls the shift, so it can show non-monotonicity | clustering, aggregation, metric choice |

The controlled arm answers: *if the shift could be dialled, would the mapping be monotone?*
The observational arm answers: *in a deployment, is the mapping usable?* Both answers are
needed, and they are not the same answer.

**5.1 Chest radiography.** Images from NIH ChestX-ray14, split by patient into 8,000
training, 3,000 reference and 3,000 monitoring images, with CheXpert as an external site. The
monitor watches either a frozen image embedding (the input channel) or the model's own
predicted probabilities (the output channel). The acquisition shift is a gamma transform
applied to the monitoring stream, which can be dialled continuously and is physically
meaningful (window width and level). A label-prior shift reweights the case mix exactly,
without touching a single pixel.

**5.2 Sepsis.** MIMIC-IV, 8,000 patients, 52 dynamic variables, 37 static fields. The model
is a variable-length causal temporal convolutional network trained on 2008–2013 and applied
unchanged to 2014–2016, 2017–2019 and 2020–2022. The monitor watches one of four objects:
a static summary of the first day, the full 52-variable trajectory, the model's 128-d
penultimate representation, or the scalar risk trajectory. Because the drift cannot be
dialled, we also inject twenty perturbations and re-score the perturbed inputs through the
frozen network, so that harm is measured on the same patients.

---

## 6. Distance does not identify harm

![Figure 3](figures/figc_harm.svg)

**Figure 3. Monitor distance against model harm, both arms.** Left: the acquisition ladder
and the cross-site shift. Right: injected shifts in sepsis. In both panels the vertical axis
is the change in discrimination and the horizontal axis is the monitor statistic. Neither
panel shows a usable relation.

### 6.1 The controlled arm: 24 times the distance, a tenth of the harm

Sweeping the acquisition transform over a 300-fold range of monitor distance leaves macro
AUROC essentially unchanged. No level's patient-level bootstrap interval excludes zero. The
most extreme under-exposure, gamma 0.40, sits at MMD² = 0.097 and costs 0.009 AUROC (95% CI
−0.021 to +0.005).

The cross-site shift — the same probe applied to CheXpert — sits at MMD² = 0.0041, **a
twenty-fourth of that distance**, and costs an order of magnitude more: 0.128 AUROC, paired
patient-level bootstrap 95% CI 0.094 to 0.193 (Table S3).

Four realistic pipeline degradations sit at the other extreme and confirm the same thing from
the opposite end. Gaussian noise moves the monitor to MMD² = 0.370, **ninety times** the
cross-site distance, and costs 0.067 AUROC — half of what the cross-site shift costs at a
ninety-sixth of the distance. Blur, JPEG compression and down-sampling behave the same way
(0.146–0.203 in distance, 0.010–0.020 in harm).

Ordered by distance, these shifts rank almost exactly backwards.

### 6.2 The observational arm: same distance, 288-fold difference in harm

In sepsis the same inversion appears without any dataset change. Temperature in Fahrenheit
wipes out 84% of the temperature values and moves the monitor to MMD² = 0.0297; it costs
0.0004 AUROC. Charting GCS as the default value for every admission moves the monitor to
0.0333 — almost identical — and costs 0.115 AUROC. Two shifts 11% apart in distance differ
by a factor of 288 in harm.

A third comparison runs the other way: losing the entire laboratory block moves the monitor
to 0.150, four and a half times further than the GCS shift, and costs 0.015 AUROC, eight
times less.

### 6.3 Detection saturates

![Figure 4](figures/figc_saturate.svg)

**Figure 4. Detection rate within strata of realised harm, both arms pooled.** Each point is
one (shift, channel, draw-set) observation. Every shift that cost more than 0.005 AUROC was
detected with probability 1.00. Below that threshold detection ranges from 0% to 100%
depending on the shift family, not on the size of the harm.

Pooling both arms, every shift whose realised harm exceeded 0.005 AUROC was detected with
probability 1.00 (Figure 4). The monitor is therefore not merely coarse: within the harmful
range it carries no information at all about how harmful a shift is. Detection answers "did
something move"; it does not answer "how much".

---

## 7. Four arguments the mapping depends on

### 7.1 Which shift moved

Two shifts can be equidistant and mean different things because they move different parts of
the model.

In the imaging arm the two channels are complementary, and the pattern reverses between
families. On a mild acquisition shift the input channel detects 82% of replications against
29% for the output channel; on a label-prior shift the output channel detects 100% against
69%. A monitor that watches the images is blind to a change in who is being imaged, and a
monitor that watches the scores is blind to a change in how the images were acquired.

In the sepsis arm, dropping every laboratory channel moves the trajectory monitor four and a
half times further than the GCS artefact, and costs eight times less AUROC. The two shifts
are both "the inputs changed"; they are not the same event.

**Consequence.** A distance threshold calibrated on one family does not transfer to another.
The imaging arm shows this most sharply: the cross-site shift is 24 times smaller than the
worst gamma level and ten times more harmful.

### 7.2 Which sample is inferred over

This argument is only visible in the arm that has clustering.

We drew 40 random subject-level splits of the sepsis control era. Both halves come from the
same distribution, so any rejection is a false alarm. Permuting patients gives 0.05;
permuting admissions gives 0.07; treating each patient-hour as an independent sample gives
**1.00** — the test rejected in every run.

The failure is not a loss of power. It is an inversion: the row-level test is not testing the
hypothesis it claims to test, because 60,000 rows carry about 2,000 effective observations.
A monitor built this way alarms continuously on a model that has not changed at all.

**Consequence.** The unit of inference belongs in the reporting contract, not in a methods
paragraph. In cohorts with frequent readmission, admission-level permutation inherits the
same problem; only the patient is safe.

### 7.3 How much was pooled

The same drift, measured on the same data, yields a detection rate that depends on how much
data one comparison aggregates.

In sepsis, the natural 2017–19 drift is detected with probability 1.00 by a pooled
800-versus-800 test. Monitored prospectively as a CUSUM over 100-admission batches — the
regime a deployment actually operates in — the same drift is caught in 8–14% of streams
within seven batches, at a nominal 5% per-stream false-alarm rate (Table S14). Nothing about
the statistic changed; only the amount of data in one look.

The imaging arm shows the same dependence with a clean dose: at 1,500 monitoring images the
input channel detects 93% of mild acquisition shifts; at 450 images, 33%.

**Consequence.** A reported detection rate is not a property of the monitor. It is a property
of the monitor, the sample size and the aggregation window, and quoting it without those is
uninterpretable.

### 7.4 Which metric defines harm

![Figure 5](figures/figc_metric.svg)

**Figure 5. The same shift under two metrics.** Each point is one shift, placed by its change
in AUROC and in AUPRC. The dashed line is agreement. Points far from it are shifts whose
verdict depends on the metric. The imaging series sits exactly on the vertical axis: AUROC is
unchanged by construction under a pure prevalence shift.

The right-hand side of the monitoring assumption — "harm" — is itself a choice, and the
choice can reverse the verdict.

In the imaging arm a label-prior shift leaves AUROC **exactly** unchanged, by construction,
while AUPRC rises from 0.385 to 0.727 and PPV at the operating point rises from 0.089 to
0.414. The model has not changed at all; the same ranking is worth much more or much less
depending on who walks through the door.

In the sepsis arm the disagreement runs the other way, and at constant prevalence. A six-hour
charting delay moves AUROC by −0.021 (95% CI −0.063 to +0.023), an interval containing zero,
while AUPRC falls by −0.163 (95% CI −0.198 to −0.117) on the same admissions, with the same
labels and the same scores. The delay compresses the score distribution downward; the global
ranking survives and the precision–recall trade-off near the operating point does not.

Both numbers are correct. AUROC asks whether the model can rank at all; AUPRC asks how it
behaves where a 3.7%-prevalence deployment operates. A monitoring report that quotes one
number has already decided whether the alarm matters, usually without saying so.

**Consequence.** "The model is fine" is not a statement that a single rank statistic can
support. Any drift report should carry AUROC and AUPRC, state the prevalence, and say whether
prevalence moved.

### 7.5 Summary

**Table 2. The four hidden arguments and the evidence for each.**

| Argument | Claim | Chest radiography | Sepsis |
|---|---|---|---|
| Which shift moved | equidistant shifts mean different things | input 82% vs output 29% on acquisition; 69% vs 100% on label prior | labs missing MMD² 0.150 / −0.015 vs GCS 0.033 / −0.115 |
| Which sample | the unit decides validity | not applicable (one image = one patient) | row-level permutation: 100% false alarms; patient-level: 5% |
| How much was pooled | detection rate is a property of the aggregation | 93% at 1,500 images vs 33% at 450 | 100% pooled vs 8–14% prospective at 100 per batch |
| Which metric | the verdict depends on the outcome measure | AUROC flat, AUPRC 0.385→0.727, PPV 0.089→0.414 | AUROC −0.021 (n.s.) vs AUPRC −0.163 at constant prevalence |

---

## 8. Implications for monitoring practice

**8.1 A monitoring report should state five things.** The statistic and the object it was
computed on; the shift family it is sensitive to; the inferential unit; the sample size and
the aggregation window; and the performance metric with its prevalence. Four of these are the
hidden arguments; the fifth is the statistic itself.

**8.2 A monitor should not be described as a proxy.** It measures the population. The honest
claim is "the population the model sees has moved in this direction, in these variables, at
this hour", which is a hypothesis generator, not a verdict.

**8.3 The loop must be closed by measurement.** When a monitor fires, the next step is to
measure the model on the new batch, not to extrapolate from the distance. If labels are not
available, the monitor's output should be used to prioritise which batches get labelled.

**8.4 Localisation is the under-used capability.** A distance tells you that something moved.
The max-$T$ procedure tells you which variable and which hour, and in the sepsis arm it
identified potassium and sodium as the only variables surviving family-wise correction for
the 2017–19 drift. That is actionable in a way a scalar is not.

**8.5 What would change our conclusion.** A shift family in which distance and harm are
tightly coupled across families, or a metric that is invariant to calibration-in-the-large
and to prevalence while still reflecting deployment value. We know of neither.

---

## 9. Limitations

- **Two sites, two models, two outcomes.** We claim existence, not generality. Each of the
  four arguments is demonstrated on real data, but the base rates we report are properties of
  these cohorts.
- **No clinical outcomes.** We measure discrimination, not decisions or patients. A decision
  curve analysis on both arms is the natural next step and is not attempted here.
- **The imaging arm uses one frozen backbone for the ladder.** A second, stronger CXR-
  pretrained arm agrees in sign but not in magnitude (−0.028 versus +0.001 at gamma 0.70), so
  the size of the acquisition effect depends on the model. This is itself further evidence
  that the map is not a function of the distance alone.
- **The sepsis natural drift is confounded.** Prevalence falls by half between eras, so AUROC
  and AUPRC changes mix case-mix with degradation. We decompose AUPRC but not AUROC.
- **The sequential evaluation is synthetic in its timing.** MIMIC dates are shifted per
  subject, so the change point is imposed rather than observed. Detection delays are
  statements about the accrual of evidence, not about calendar months.
- **The cross-site harm has two estimates.** A paired patient-level bootstrap gives −0.128
  (95% CI −0.193 to −0.094); the raw difference of macro AUROCs is −0.161, and roughly half
  of that survives a correction for CheXpert's uncertain labels. We report the paired
  estimate as primary and note the raw difference.
- **Scores are uncalibrated in the sepsis arm**, by the model authors' design. Calibration
  drift is therefore out of scope, with the partial exception of Section 7.4.

---

## 10. Conclusion

Drift monitoring rests on an assumption that has been validated circularly: producers of
shifts certify the detectors of shifts. Tested against the model's measured performance on
the same data, in a controlled modality and an observational one, the assumption fails —
along four axes, each of which is invisible to the monitor and each of which changes the
conclusion.

This is not an argument against monitoring. A model whose inputs have moved is a model about
which something is known, and knowing which variables moved and when is useful. It is an
argument against the specific inferential step from a distance to a verdict, and for a
reporting contract that makes the four hidden arguments explicit.

---

## References

(to be typeset; keys follow `paper/main.tex`)

---

## Supplementary material

- S1 Cohort description and model performance, both arms
- S2 The four channels and the kernel
- S3 Imaging: per-finding AUROC and the cross-site table
- S4 Imaging: analytic versus bootstrap CUSUM limits; k sensitivity
- S5 Imaging: shadow versus reference calibration
- S6 Sepsis: inference unit, size calibration
- S7 Sepsis: per-variable and per-band localisation
- S8 Sepsis: the twenty perturbations and the damage ladder
- S9 Sepsis: prevalence decomposition
- S10 Sepsis: sequential monitoring and sample size
- S11 Sepsis: feature-map comparison
- S12 Robustness to window and coverage weight
