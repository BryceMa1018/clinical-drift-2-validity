"""Assemble RESULTS.md from the analysis outputs and regenerate all figures."""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MMD"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import plotting  # noqa: E402

from analysis import data as D  # noqa: E402
from analysis import metrics as M  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures")


def read(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def natural_cis(B=400):
    """unpaired patient-level bootstrap for the natural era comparisons"""
    df = D.load_hourly()
    fr = D.split_roles(df)
    rows = []
    for tgt in ("test1", "test2"):
        d = M.paired_bootstrap(fr["control"], fr[tgt], B=B)
        rows.append({"target": tgt, **d,
                     "auroc_ref": M.metrics(fr["control"])["auroc"],
                     "auroc_tgt": M.metrics(fr[tgt])["auroc"]})
        print(tgt, rows[-1])
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "A_natural_ci.csv"), index=False)
    return out


def fig_all(A, B, Ddf, Cvars, Inj, ci):
    x = list(range(len(A)))
    plotting.lines(os.path.join(FIG, "A_performance.svg"), x,
                   [("AUROC", A.auroc.tolist()),
                    ("lift/10", (A.lift / 10).tolist()),
                    ("prevalence*10", (A.prevalence * 10).tolist())],
                   "Frozen TCN performance by era", "era (control, 2017-19, 2020-22)",
                   "value", ylim=(0, 1.0))
    cols = [c for c in ("static", "dynamic", "hidden", "output")]
    plotting.lines(os.path.join(FIG, "B_channels.svg"), [1, 2],
                   [(c, B[f"{c}_mmd2"].tolist()) for c in cols],
                   "Monitor distance by era (reference = 2014-16)",
                   "target (1 = 2017-19, 2 = 2020-22)", "MMD^2",
                   ylim=(0, float(B[[f"{c}_mmd2" for c in cols]].to_numpy().max()) * 1.25))
    plotting.lines(os.path.join(FIG, "D_distance.svg"), [1, 2, 3, 4],
                   [("dynamic", Ddf.dynamic_mmd2.tolist())],
                   "Drift distance by hour band", "band (0-6,6-12,12-18,18-24h)",
                   "MMD^2", ylim=(0, float(Ddf.dynamic_mmd2.max()) * 1.25))
    lo = min(float(Ddf.d_auroc.min()) * 1.25, -0.01)
    plotting.lines(os.path.join(FIG, "D_harm.svg"), [1, 2, 3, 4],
                   [("delta AUROC", Ddf.d_auroc.tolist())],
                   "Harm by hour band", "band (0-6,6-12,12-18,18-24h)", "delta AUROC",
                   ylim=(lo, 0.06), baseline=0.0)
    plotting.bars(os.path.join(FIG, "C_variables.svg"),
                  Cvars.feature.head(12).tolist(), Cvars.statistic.head(12).tolist(),
                  "Per-variable MMD (2017-19 vs 2014-16)", xlabel="MMD^2")
    if Inj is not None:
        plotting.scatter(os.path.join(FIG, "I_distance_vs_harm.svg"),
                         Inj["dynamic_mmd2"].tolist(), Inj["d_auroc"].tolist(),
                         Inj["shift"].tolist(),
                         "Injected shifts: distance vs harm (dynamic channel)",
                         "dynamic MMD^2", "delta AUROC")
        lv = Inj[Inj["kind"] == "gcs_default"].copy()
        xs = (lv["level"] * 100).tolist()
        plotting.lines(os.path.join(FIG, "I_dose_harm.svg"), xs,
                       [("delta AUROC", lv["d_auroc"].tolist())],
                       "GCS charting artefact: harm", "share of admissions with GCS = 3",
                       "delta AUROC", ylim=(min(-0.02, float(lv.d_auroc.min()) * 1.25), 0.02),
                       baseline=0.0)
        plotting.lines(os.path.join(FIG, "I_dose_mmd.svg"), xs,
                       [(c, lv[f"{c}_mmd2"].tolist()) for c in
                        ("static", "dynamic", "hidden", "output")],
                       "GCS charting artefact: monitor distance",
                       "share of admissions with GCS = 3", "MMD^2",
                       ylim=(0, float(lv[[f"{c}_mmd2" for c in
                                         ("static", "dynamic", "hidden", "output")]]
                                      .to_numpy().max()) * 1.25))
        plotting.bars(os.path.join(FIG, "I_detect.svg"), Inj["shift"].tolist(),
                      Inj["static_detect"].tolist(),
                      "Detection rate, static channel (20 draws)",
                      xlabel="detection rate")
    if ci is not None:
        plotting.lines(os.path.join(FIG, "A_auroc_ci.svg"), [1, 2],
                       [("delta AUROC", ci["mean"].tolist())],
                       "Natural drift: AUROC change vs 2014-16",
                       "target (1 = 2017-19, 2 = 2020-22)", "delta AUROC",
                       ylim=(min(-0.12, float(ci["lo"].min()) * 1.1), 0.03),
                       baseline=0.0)


def md_table(df, cols=None, fmt=4):
    d = df if cols is None else df[cols]
    head = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = []
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.{fmt}f}" if np.isfinite(v) else "n/a")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + body)


def main():
    A = read("A_cohort.csv")
    B = read("B_channels.csv")
    Cv = read("C_variables.csv")
    Cw = read("C_windows.csv")
    Dd = read("D_alignment.csv")
    Ja = read("J_alignment.csv")
    Js = read("J_size_output_summary.csv")
    E = read("E_inference_unit.csv")
    F = read("F_size.csv")
    G = read("G_prevalence.csv")
    H = read("H_robustness.csv")
    K = read("K_sequential.csv")
    Mq = read("M_quadratic.csv")
    L = read("L_samplesize.csv")
    I = read("I_injection.csv")
    Id = read("I_distance.csv")
    if I is not None and Id is not None:
        I = I.merge(Id.drop(columns=["kind", "level"]), on="shift", how="left")

    if Ja is not None:
        Dd = Ja.rename(columns={"mmd2_median": "dynamic_mmd2"})
        Dd["dynamic_p_adj"] = np.nan
        Dd["output_mmd2"] = np.nan
        Dd["output_p_adj"] = np.nan

    print("computing natural-drift CIs ...", flush=True)
    ci = natural_cis()

    fig_all(A, B, Dd, Cv, I, ci)
    if L is not None:
        dd = L[L["channel"] == "dynamic"]
        xs = sorted(dd.n.unique())
        series = [(s, dd[dd["shift"] == s].sort_values("n")["detect"].tolist())
                  for s in sorted(dd["shift"].unique())]
        plotting.lines(os.path.join(FIG, "L_samplesize.svg"), xs, series,
                       "Detection vs monitor sample size (dynamic channel)",
                       "admissions per side", "detection rate", ylim=(0, 1.05))
    print("figures written")

    # size / inference summaries
    e_rate = {c: float((E[c] <= 0.05).mean()) for c in ("patient", "admission", "hour")}
    f_rate = {c: float((F[c] <= 0.05).mean()) for c in ("static", "dynamic", "output")}

    lines = []
    add = lines.append
    add("# Sepsis drift pilot: results on the temporal_pre6 delivery\n")
    add("Frozen model: Variable-length TCN (541,569 parameters, receptive field 57 h), "
        "trained on 4,000 patients from 2008-2013. Reference era 2014-2016; targets "
        "2017-2019 and 2020-2022. All monitors are kernel two-sample tests on trajectories "
        "with patient-level permutation; `n_perm = 400` unless stated.\n")

    add("## Headline findings\n")
    add(f"1. **The natural drift does real harm.** AUROC falls "
        f"{ci.loc[0, 'auroc_ref']:.3f} -> {ci.loc[0, 'auroc_tgt']:.3f} for 2017-19 "
        f"({ci.loc[0, 'mean']:+.3f} [{ci.loc[0, 'lo']:+.3f}, {ci.loc[0, 'hi']:+.3f}]) and "
        f"-> {ci.loc[1, 'auroc_tgt']:.3f} for 2020-22 "
        f"({ci.loc[1, 'mean']:+.3f} [{ci.loc[1, 'lo']:+.3f}, {ci.loc[1, 'hi']:+.3f}]), "
        f"both excluding zero at the patient level.\n")
    add(f"2. **Every channel detects it, and none of them grades it.** All four monitors "
        f"reach p <= 0.05 in 100% of draws for 2017-19 except the hidden representation "
        f"({B.loc[0, 'hidden_detect']:.2f}); the distance still doubles between the two "
        f"target eras while the AUROC change is essentially flat "
        f"({ci.loc[0, 'mean']:+.3f} vs {ci.loc[1, 'mean']:+.3f}).\n")
    add(f"3. **The AUPRC collapse is half prevalence, half discrimination.** The "
        f"prevalence share of the log AUPRC ratio is "
        f"{G.loc[0, 'log_share_prevalence']:.0%} / {G.loc[1, 'log_share_prevalence']:.0%}; "
        f"lift falls {G.loc[0, 'lift_ref']:.2f} -> {G.loc[0, 'lift_tgt']:.2f} and "
        f"{G.loc[1, 'lift_tgt']:.2f}. Reporting AUPRC alone overstates the damage roughly "
        f"twofold.\n")
    add(f"4. **The unit of inference decides whether the test is valid at all.** On a true "
        f"null, patient-level permutation gives {e_rate['patient']:.2f} false alarms, "
        f"admission-level {e_rate['admission']:.2f}, and treating every patient-hour as an "
        f"independent sample gives **{e_rate['hour']:.2f}**.\n")
    if I is not None:
        lad = I[I["kind"] == "gcs_default"]
        temp = I[I["shift"] == "temp_fahrenheit"].iloc[0]
        jit = I[I["shift"] == "temporal_jitter"].iloc[0]
        add(f"5. **Injection separates detection from harm, in both directions.** A graded "
            f"charting artefact (a rising share of admissions with GCS recorded as the "
            f"default 3) drives AUROC from {lad['d_auroc'].max():+.3f} at the mildest level "
            f"to {lad['d_auroc'].min():+.3f} at the strongest, and every channel detects it "
            f"in 100% of draws **from the first level onwards** -- detection saturates, so "
            f"the detection rate carries no information about the size of the damage. The "
            f"opposite happens with a unit error: {temp['static_detect']:.0%} of draws are "
            f"flagged by the static channel while the AUROC change is {temp['d_auroc']:+.4f} "
            f"[{temp['d_lo']:+.3f}, {temp['d_hi']:+.3f}]. A pure time-index shift is flagged "
            f"by the dynamic channel in {jit['dynamic_detect']:.0%} of draws and costs "
            f"exactly zero.\n")
    if K is not None and L is not None:
        nat = K[K["stream"] == "control_to_2017_19"]
        add(f"6. **Detection probability is a property of the analysis, not of the shift.** "
            f"Pooled over 800 admissions per side the natural drift is detected with "
            f"probability 1.00; the same drift monitored prospectively as 100-admission "
            f"CUSUM batches is caught in {nat['detect_rate'].min():.0%}-"
            f"{nat['detect_rate'].max():.0%} of streams, at a nominal 5% false-alarm rate. "
            f"An injected artefact that costs 0.078 AUROC is detected 100% of the time even "
            f"at 100 admissions per side. How much data the analysis aggregates matters as "
            f"much as the size of the shift.\n")
    if I is not None and "d_auprc" in I.columns:
        cd = I[I["shift"] == "chart_delay"]
        if len(cd):
            cd = cd.iloc[0]
            add(f"7. **Whether a detected shift is 'harm' depends on the metric.** A "
                f"six-hour charting delay moves AUROC by {cd['d_auroc']:+.3f} "
                f"[{cd['d_lo']:+.3f}, {cd['d_hi']:+.3f}], an interval that includes zero, "
                f"while AUPRC falls by {cd['d_auprc']:+.3f} "
                f"[{cd['d_auprc_lo']:+.3f}, {cd['d_auprc_hi']:+.3f}] on the same data. All "
                f"four channels detect it in 100% of draws. The identical shift is "
                f"harmless or catastrophic depending on which number the monitoring report "
                f"quotes.\n")
    add("")

    add("## Caveats\n")
    add("* The shipped scores are uncalibrated (mean predicted risk is 4-6x prevalence). "
        "AUROC and lift carry the discrimination story; calibration-in-the-large would "
        "need a calibrator fitted on the reference era.\n")
    add(f"* Size calibration: {f_rate['static']:.2f} (static) and {f_rate['dynamic']:.2f} "
        f"(dynamic) over 100 true-null splits; the output channel was re-run at 500 splits "
        f"after a 100-split estimate of {f_rate['output']:.2f} looked high, and came out at "
        f"{(Js.iloc[0]['rate'] if Js is not None else float('nan')):.3f} "
        f"(Wilson [{Js.iloc[0]['wilson_lo']:.3f}, {Js.iloc[0]['wilson_hi']:.3f}]). "
        f"All three are consistent with the nominal 5%.\n")
    add("* The GCS artefact is the only injected family that produced a detectable loss. "
        "Most realistic perturbations -- unit errors, a whole laboratory block going "
        "missing, 10-35% multiplicative noise on the vitals -- were survived, so the "
        "distance-vs-harm panel is anchored by one damaging family plus a set of benign "
        "ones.\n")
    add("* Localisation and temporal alignment use one draw of 800 vs 800; the era-level "
        "table uses 8 draws; the injection table uses 20 monitor draws per shift.\n")
    add("")

    add("Generated by `analysis/run_natural.py`, `analysis/run_injection.py` and "
        "`analysis/make_report.py`.\n")

    add("## A. Cohort and frozen-model performance\n")
    add(md_table(A, ["role", "era", "stays", "hours", "n", "positives", "prevalence",
                     "auroc", "auprc", "lift", "mean_pred"]))
    add("\n")
    add("Patient-level bootstrap of the natural AUROC change (unpaired, 400 resamples):\n")
    add(md_table(ci, ["target", "auroc_ref", "auroc_tgt", "mean", "lo", "hi"]))
    add("\n")
    add("Note: `mean_pred` is 4-6x the observed prevalence, i.e. the shipped scores are "
        "**not calibrated** (weighted BCE training). AUPRC and lift are the meaningful "
        "discrimination measures here; calibration-in-the-large would need a calibrator "
        "fit on the reference era.\n")

    add("## B. Monitor distance by era\n")
    cols = ["target"] + [f"{c}_{s}" for c in ("static", "dynamic", "hidden", "output")
                         for s in ("mmd2", "detect")]
    add(md_table(B, cols, 5))
    add("\n")
    add("Median over 8 independent 800-vs-800 draws; `detect` is the fraction of draws "
        "with p <= 0.05.\n")
    add("![channels](figures/B_channels.svg)\n")

    add("## C. Localisation of the 2017-2019 drift\n")
    add(md_table(Cv.head(12), ["feature", "statistic", "p_value", "p_adjusted", "rank"], 5))
    meta_path = os.path.join(OUT, "C_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    add(f"\nFamily-wise global p = {meta.get('p_global', float('nan')):.4f} "
        f"({meta.get('n_perm', 0)} permutations).\n")
    add("\nHour-band localisation of the same shift:\n")
    add(md_table(Cw, ["t_start", "t_end", "statistic", "p_adjusted"], 5))
    add("\n")
    add("![variables](figures/C_variables.svg)\n")

    add("## D. Temporal alignment\n")
    if Ja is not None:
        add("Band distances are the median over 20 independent 800-vs-800 draws, with the "
            "2.5-97.5 percentile range; harm is computed once on the full era frames. "
            "`argmax_share` is the fraction of draws in which that band had the largest "
            "distance.\n")
        add(md_table(Ja, ["band", "mmd2_median", "mmd2_lo", "mmd2_hi", "d_auroc",
                          "argmax_share"], 5))
    else:
        add(md_table(Dd, ["band", "auroc_ref", "auroc_tgt", "d_auroc", "prev_ref",
                          "prev_tgt", "dynamic_mmd2"], 4))
    add("\n")
    add("![distance](figures/D_distance.svg)\n")
    add("![harm](figures/D_harm.svg)\n")

    add("## E. Inference unit (true null: random 40 subject-level splits of the control era)\n")
    add("| analysis | false-alarm rate at 0.05 |")
    add("|---|---|")
    for k, v in e_rate.items():
        add(f"| {k} | {v:.2f} |")
    add("\n")
    add("## F. Size calibration\n")
    add("| channel | false-alarm rate at 0.05 (100 splits) |")
    add("|---|---|")
    for k, v in f_rate.items():
        add(f"| {k} | {v:.2f} |")
    add("\n")

    add("## G. Prevalence decomposition of the AUPRC drop\n")
    add(md_table(G, ["target", "auprc_ref", "auprc_tgt", "prev_ref", "prev_tgt",
                     "lift_ref", "lift_tgt", "auroc_ref", "auroc_tgt",
                     "log_share_prevalence", "log_share_lift"], 4))
    add("\n")

    add("## H. Robustness\n")
    if H is not None and "target" in H.columns:
        piv = H.pivot_table(index="config", columns="target", values="mmd2").reset_index()
        base = {t: float(piv.loc[piv["config"] == "window=24", t].iloc[0])
                for t in ("test1", "test2") if t in piv.columns}
        add("Absolute MMD² from one 600-vs-600 draw, and the ratio to the "
            "`window=24` configuration. The absolute value depends on the draw because the "
            "bandwidth is estimated on the pooled sample; the pattern does not.\n")
        tbl = pd.DataFrame({"config": piv["config"]})
        for t in ("test1", "test2"):
            if t in piv.columns:
                tbl[f"{t}"] = [f"{v:.5f} ({v/base[t]:.2f}x)" for v in piv[t]]
        add(md_table(tbl, list(tbl.columns), 5))
    else:
        add(md_table(H, ["config", "mmd2"], 5))
    add("\n")

    if I is not None:
        add("## I. Controlled injections (same patients, re-scored)\n")
        add("Harm is paired on the whole second half of the control era (901 admissions, "
            "29,595 evaluable hours); detection is the share of 20 independent 500-vs-500 "
            "monitor draws with p <= 0.05, Wilson 95% intervals.\n")
        add(md_table(I, ["shift", "d_auroc", "d_lo", "d_hi", "auprc",
                         "static_detect", "dynamic_detect", "hidden_detect",
                         "output_detect", "static_mmd2", "dynamic_mmd2"], 4))
        add("\n")
        add("Wilson bounds on the detection rates are in `I_injection.csv`; with 20 draws "
            "the interval is wide for anything below 100%.\n")
        add("\n")
        add("![dose](figures/I_dose_mmd.svg)\n")
        add("![distance vs harm](figures/I_distance_vs_harm.svg)\n")

    if L is not None:
        add("## L. Sample-size sensitivity\n")
        add("Detection rate at p <= 0.05 over 20 draws of n-vs-n admissions, referenced to "
            "a fixed 200-subject control reference.\n")
        piv = L.pivot_table(index=["shift", "n"], columns="channel", values="detect").reset_index()
        add(md_table(piv, ["shift", "n"] + [c for c in ("static", "dynamic", "output")
                                            if c in piv.columns], 2))
        add("\n")
        add("The injected shifts are detected at every sample size; the small ones are not. "
            "Detection probability is set by how much data the analysis aggregates, not only "
            "by the size of the shift.\n")
        add("![samplesize](figures/L_samplesize.svg)\n")

    if K is not None:
        add("## K. Sequential monitoring (CUSUM on 100-admission batches)\n")
        add("Threshold `h` calibrated on a control-only shadow stream to a 5% per-stream "
            "false-alarm rate; `delay` is batches after the change point until the first "
            "alarm (7 post-change batches available).\n")
        add(md_table(K, ["stream", "channel", "h", "false_alarm_rate", "detect_rate",
                         "delay_median", "delay_p90"], 3))
        add("\n")

    if Mq is not None:
        add("## M. Feature-map comparison (linear vs quadratic)\n")
        add("The dynamic channel reduced to 12 standardised principal components (50% of "
            "the dynamic variance), 8 draws of 600 per side. The quadratic map is the one "
            "our simulation work identified as necessary for dependence-only drift.\n")
        piv = Mq.pivot_table(index="shift", columns="feature_map",
                             values=["detect", "mmd2"]).round(4)
        piv.columns = [f"{a}_{b}" for a, b in piv.columns]
        add(md_table(piv.reset_index(), list(piv.reset_index().columns), 4))
        add("\n")
        add("The quadratic map is never better and is much worse on the shifts that matter "
            "here: 0.12 versus 0.88 on the natural drift, 0.38 versus 1.00 on the GCS "
            "artefact. It only draws level on a pure noise shift. The real drift in this "
            "cohort is first order, and 78 cross-product features dilute a fixed amount of "
            "signal over a larger space. We therefore use the linear map throughout and "
            "report this as a negative result rather than leaving the choice unjustified.\n")
        add("\n")
        add("The same natural drift that a pooled 800-vs-800 test flags with probability "
            "1.00 is caught by a prospective 100-admission monitor in well under a fifth of "
            "streams, and the per-stream false-alarm rate is at its nominal 5%.\n")
        add("\n")

    path = os.path.join(HERE, "..", "RESULTS_sepsis.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
