# Method

This note records why the test is what it is. It starts from the textbook two-sample MMD
and adds one step at a time, stating at each step what is assumed and what would break.

---

## 1. The textbook object

For a set `X`, a symmetric positive-definite kernel `k` and two probability measures `P`,
`Q` on `X` with finite mean embeddings,

```
MMD_k^2(P, Q) = || mu_P - mu_Q ||^2_{H_k}
              = E k(X, X') + E k(Y, Y') - 2 E k(X, Y)
```

where `H_k` is the reproducing kernel Hilbert space of `k` and `mu_P = E[k(X, .)]`.

`MMD_k` is always a pseudo-metric. It is a metric exactly when `k` is **characteristic**,
i.e. when `P -> mu_P` is injective. Only characteristic kernels give a consistent test.

Two properties matter for what follows:

* the definition uses `k` and nothing else — there is no requirement that `X` be a
  Euclidean space, or that its elements have a common length;
* the permutation test built on the U-statistic is **exact in finite samples** for any
  symmetric `k`, regardless of whether it is characteristic. Characteristic-ness buys
  consistency (power against every alternative as `n -> infinity`), not validity.

## 2. The data

An admission `i` contributes a chain of observations

```
pi_i = { (t_ij, z_ij) }_{j=1..T_i},   0 <= t_i1 < ... < t_iT_i,  z_ij in R^d
```

with `T_i` varying across admissions and `t_ij` the hours since ICU admission. The cohort
is a sample from a distribution on

```
X = disjoint union over T >= 1 of  R^{T x d}
```

which is a countable disjoint union of Polish spaces, hence Polish. It is not `R^D` for
any `D`, and no fixed-length representation exists.

Two things are being modelled separately, and it pays to keep them apart:

```
F_i  in L2([0, T_max]; R^d)       the underlying trajectory  (what we care about)
tau_i = { t_i1, ..., t_iT_i }     the observation process    (when it was charted)
z_ij = F_i(t_ij) + noise
```

This split decides what the test can claim. The null

```
H0  : law(pi | reference) = law(pi | target)
```

is a statement about the joint law of trajectory *and* observation times. The sharper

```
H0' : law(F | reference) = law(F | target)
```

is what most clinical questions actually ask. `H0'` implies `H0` only when the observation
process is non-informative about the trajectory; when it is not (sicker patients stay
longer), the two nulls differ, and the window policy below is what keeps `H0'` as the
target.

## 3. The obstacle

Three things block a direct application of section 1:

1. `T_i` differs, so there is no common vector length;
2. the timestamps differ, so even equal lengths do not line up pointwise;
3. flattening onto a common grid of `G` hours gives `G * d` dimensions, and test power
   decays as that dimension grows (Wynne & Duncan 2020, section 4).

The naive repairs are worse than they look:

* **pad to the longest stay and flatten.** The padded segment is invented data whose
  values correlate with length of stay. Measured: type-I error 0.50 with a nominal 0.05
  when the cohorts differ only in length of stay and the markers trend.
* **plug a dynamic-time-warping or Fréchet distance into `exp(-d^2 / 2 sigma^2)`.** Those
  are not Hilbert norms, and the resulting matrix need not be positive definite, in which
  case there is no RKHS, `MMD^2` can be negative, and the permutation test has no meaning.

## 4. The step that unlocks it

> **Lemma (pull-back).** If `k` is positive definite on `Y` and `R : X -> Y` is any map,
> then `k~(x, x') = k(Rx, Rx')` is positive definite on `X`, and
> `MMD_{k~}(P, Q) = MMD_k(R#P, R#Q)`.

Proof: positive definiteness is a statement about the quadratic form on
`{Rx_i}`, which is a subset of `Y`; the mean embedding of `P` under `k~` equals that of
`R#P` under `k`.

The lemma is the whole licence for what follows: *any* deterministic map from chains into
*any* Hilbert space yields a valid MMD on chains. Nothing in it mentions a common length.
The problem is thereby reduced to a modelling choice: which `R`.

## 5. Choosing `R`: chains into `L2`

Take the piecewise-linear reconstruction

```
f = R(pi),   f_c(t) = linear interpolation of { (t_j, z_jc) } on [0, T*]
             clamped to the first / last observed value outside [t_1, t_T]
```

`R` is Borel, is defined for every chain of any length, and is applied identically to both
cohorts.

What happens to "unequal length" is now explicit. With `h_i` the largest sampling gap,

```
|| R(pi_i) - F_i ||_{L2}  <=  C h_i^2 ||F_i''||_inf
                             + ( integral_{t_iT_i}^{T*} | z_iT_i - F_i(t) |^2 dt )^{1/2}
```

The first term is the interpolation error (tiny for hourly data); the second is the
*fabricated* segment between discharge and `T*`, and it grows with a systematic time trend.
That second term is the only reason the window policy matters, and the coverage weight is
designed to suppress it.

The paper's Proposition 4 gives the matching statement at the level of the statistic: the
difference between the MMD computed on true curves and on reconstructions is bounded by a
constant times the mean reconstruction error. Interpolation is therefore a **bias, not a
validity problem**, as long as the reconstruction is label-blind.

## 6. The kernel

On `L2_w := L2_w([0, T*]; R^d)` with

```
<f, g>_w = sum_c integral_0^{T*} w(t) f_c(t) g_c(t) dt ,      w >= 0 fixed
```

use the squared-exponential kernel

```
k(f, g) = exp( - || f - g ||^2_w / (2 sigma^2) )
```

### 6.1 Positive definiteness in infinite dimensions

Write `||f - g||^2 = ||f||^2 + ||g||^2 - 2 <f, g>`, so

```
k(f, g) = a(f) a(g) K(f, g),   a(f) = exp(-||f||^2 / 2 sigma^2),  K(f, g) = exp(<f,g>/ sigma^2)
```

and expand the second factor. Because `<f, g>` is a scalar and `|f|, |g| < infinity`, the
series converges absolutely:

```
K(f, g) = sum_{n>=0} (1 / (n! sigma^{2n})) < f^{tensor n}, g^{tensor n} >
```

Each term is the inner product of the feature map `f -> f^{tensor n}` and is therefore
positive definite; a sum with positive coefficients is positive definite; multiplying by
`a(f) a(g) > 0` is a diagonal rescaling and preserves positive definiteness:

```
sum c_i c_j k(f_i, f_j) = sum c~_i c~_j K(f_i, f_j) >= 0,   c~_i = c_i a(f_i)
```

Nothing in this argument uses finite dimension. That is why the infinite-dimensional
Hilbert space is harmless: the kernel only touches `f` and `g` through the scalar
`<f, g>`.

### 6.2 Why `MMD = 0` implies `P = Q`

For a translation-invariant kernel `k(f, g) = psi(f - g)` with `psi = Lam-hat` for a
positive measure `Lam` (Bochner, in the infinite-dimensional case via the
Minlos–Sazanov theorem),

```
MMD_k^2(P, Q) = integral | phi_P(h) - phi_Q(h) |^2 dLam(h),   phi_P(h) = integral exp(i <h, f>) dP(f)
```

the squared `L2(Lam)` distance between the two characteristic functionals. For the
Gaussian kernel `Lam = N(0, sigma^{-2} I)`, which has full support, so `MMD = 0` forces the
characteristic functionals to agree everywhere and hence `P = Q`.

> **Theorem (Wynne & Duncan 2020, Thm 12).** For a real separable Hilbert space and
> `T = I`, the squared-exponential kernel is characteristic. More generally (Thm 4), for a
> Polish space `X`, a Hilbert space `Y` and an admissible (Borel, continuous, injective)
> map `T : X -> Y`, the kernel `exp(-||Tx - Ty||^2 / 2 sigma^2)` is characteristic.

### 6.3 The admissible map is a modelling choice, not a detail

The default `T = I` compares first-order structure. It is provably blind to a change that
preserves each channel's marginal law and only alters the *cross-channel* dependence,
because the L2 norm sums over channels and the change cancels in that sum. We verified this
directly: a simulator whose cross-channel correlation drops from `|rho| ~ 0.37` to `~0.02`
while every marginal is untouched leaves the pairwise distance distribution identical to
three decimal places (mean 25.60 vs 25.66, sd 4.46 vs 4.47).

Choosing `T(f) = (f_c f_d)_{c <= d}` puts the covariance structure into the distance, and
that map detects the same change with power 1.00 in our simulations. Both maps are
characteristic, so both tests are valid; they are different views, and a monitoring report
should show both rather than pick one.

## 7. Estimation and the permutation test

For a pooled cohort of `n = n_1 + n_2` admissions, compute the Gram matrix `K` once. The
statistic for any labelling `z in {0,1}^n` is the U-statistic

```
MMD^2_u(z) = (z'Kz - sum_i z_i K_ii) / (n1(n1-1))
           + ((1-z)'K(1-z) - sum_i (1-z_i) K_ii) / (n2(n2-1))
           - 2 z'K(1-z) / (n1 n2)
```

A batch of `B` relabellings is evaluated with one matrix product per block, `Z @ K`, at
cost `O(B n^2)`; `Z` is stored as booleans and processed in row blocks.

> **Proposition.** Let `H_0` make the `n` trajectories exchangeable, let `K` be fixed and
> computed from the pooled cohort without using the labels, and let `p` be the Monte Carlo
> permutation p-value. Then `P(p <= alpha) <= alpha` for every `alpha`.

Proof: under `H_0` all `C(n, n_1)` labellings are equally likely given the pooled sample,
so the permutation distribution of the statistic coincides with its conditional null
distribution; the p-value is a quantile of that conditional distribution, hence exact
conditionally and unconditionally after averaging. The condition on `K` is what makes this
work, and it is why every preprocessing step must be label-blind — including the bandwidth.

### 7.1 Patient-level permutation

The unit of exchangeability is the patient, not the admission. When one patient contributes
several admissions, permuting admissions separately would break the within-patient
dependence and make the p-value too small. `DriftTester` permutes the patient labels and
expands them to admissions, so the admission counts per group vary across permutations; the
statistic above already allows that, because `n_1` and `n_2` are computed per row.

### 7.2 Everything that touches the kernel must be label-blind

Scaling, the window, the quadrature weights, the coverage curve and the bandwidth are all
computed on the pooled cohort. Standardising with the target cohort's own moments would
make the statistic non-invariant under relabelling and destroy the proposition above. The
default `sigma = "median"` uses the median inter-admission distance of the pooled cohort,
which is invariant under relabelling; for this reason it must not be recomputed inside a
permutation loop.

## 8. The window

`T*` must be a single number for the pooled cohort. Three policies:

```
T* = min_i T_i                      no invented data, discards everything past the shortest stay
T* = 48, w(t) = w_trap(t) coverage(t)^4     recommended: fixed clinical window, tail down-weighted
T* = max_i T_i, no weight           the padded baseline: invalid under unequal follow-up
```

`coverage(t)` is the fraction of admissions still observed at `t` — a label-blind quantity.
Because `w >= 0` is fixed and positive almost everywhere, `w` merely re-weights the inner
product and the kernel stays positive definite. Measured on the simulator, with a genuine
null in which the two cohorts differ only in length of stay:

```
flat kernel padded to the longest stay      type-I error 0.50
flat kernel on a common window              type-I error 0.00
l2 kernel, T* = 48, coverage^4              type-I error 0.05
```

## 9. Localisation

Testing 62 variables or 8 time windows means testing a family of hypotheses. The
implementation uses the Westfall–Young step-down max-T procedure: sort the observed
statistics, compare the `j`-th with the permutation distribution of the maximum over
hypotheses `j..k`, then enforce monotonicity. It reuses the same permutations and accounts
for the strong dependence between hypotheses, which Bonferroni cannot.

The two families — variables and windows — are corrected separately. They answer different
questions and should be reported separately.

## 10. Assumptions

| # | Assumption | Consequence if violated |
|---|---|---|
| A1 | admissions are i.i.d. within a cohort, and the cohorts are disjoint | permutation null invalid |
| A2 | scaling, window, weights, bandwidth computed on the pooled cohort, once | p-values too small |
| A3 | the same reconstruction rule and window for both cohorts | systematic bias correlated with group |
| A4 | permutation at the patient level | p-values too small |
| A5 | `k` characteristic (holds for both feature maps) | no power against some alternatives |
| A6 | reconstruction error small, or observation process non-informative | conclusions concern `H_0`, not `H_0'` |

A1–A5 give a valid and consistent test; A6 decides how far the conclusion travels.
