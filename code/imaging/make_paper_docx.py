"""Render PAPER_DRAFT.md as a formatted DOCX suitable for journal submission.

Parses the markdown (headings, paragraphs, bold, lists, tables) and rebuilds it
with proper styles, embeds the seven figures at their first citation, and appends
the seven tables generated from the stored records.

Run:  python make_paper_docx.py
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FIGS = os.path.join(HERE, "figures", "final")
SRC = os.path.join(HERE, "PAPER_DRAFT_v2.md")
DEST = os.path.join(HERE, "PAPER_DRAFT_v2.docx")

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(10.5)
CAPTION_SIZE = Pt(8.5)

FIGURES = {
    1: ("fig1_detection_rates.png",
        "Detection and false-alarm rates over 100 replications. Mild acquisition "
        "drift (gamma 0.90) is detected significantly more often by the input "
        "channel (68% one-shot, 83% sequential) than by the output channel (41%, "
        "48%); label-prior drift is detected significantly more often by the output "
        "channel under sequential monitoring (100% vs 72%). False-alarm rates on a "
        "drift-free stream are 2-3% for all detectors."),
    2: ("fig2_dose_response.png",
        "Acquisition dose-response on NIH (30 replications per level). The 50% "
        "detection point is gamma = 0.917 for the input channel and 0.886 for the "
        "output channel on the one-shot metric. The between-channel gap is confined "
        "to the transition region and is significant only at gamma = 0.90 and 0.91."),
    3: ("fig3_temporal.png",
        "Natural drift along the archive ordering. Detector statistics are "
        "plotted against the mean original image width (green, right axis), a "
        "property no detector observes. The input channel tracks it "
        "(Spearman rho = 0.68, p = 0.011); the output channel does not reach "
        "significance (rho = 0.52, p = 0.071)."),
    4: ("fig4_label_dose.png",
        "Label-prior dose-response over seven enrichment levels. The one-shot test "
        "(a) and the sequential monitor (b) disagree: the input channel saturates "
        "immediately under the one-shot test but stays silent until prevalence 0.15 "
        "under sequential monitoring, while the output channel rises monotonically."),
    5: ("fig5_sample_size.png",
        "Sample-size sensitivity. (a) detection against monitored volume at a fixed "
        "150-image window; (b) four window geometries at a fixed 1,500-image budget, "
        "where fewer and larger windows win."),
    6: ("fig6_chexpert.png",
        "The acquisition dose-response replicated on CheXpert with the NIH-trained "
        "probe. The input channel transfers almost unchanged (50% point 0.916 versus "
        "0.922 at NIH); the output channel needs a stronger drift (0.873 versus "
        "0.900)."),
    7: ("fig7_harm.png",
        "Drift distance does not rank harm. Horizontal axis: MMD^2 of the shift. "
        "Vertical axis: change in macro AUROC caused by the same shift on the same "
        "3,000 images. The gamma ladder spans two orders of magnitude with no harm; "
        "the four operator degradations are one to two orders of magnitude further "
        "and cost 0.014-0.073 AUROC; the cross-site shift is closer than any of them "
        "and costs 0.161."),
}


# ---------------------------------------------------------------- helpers

def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def fmt(t: str) -> str:
    return t.replace("MMD^2", "MMD\u00b2")


def add_runs(paragraph, text, size=None, italic=False):
    """Add text with **bold**, *italic* and `code` spans."""
    text = fmt(text).replace("`", "")
    for chunk in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            run.bold = True
            run.italic = italic
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            run.bold = False
            run.italic = True
        else:
            run = paragraph.add_run(chunk)
            run.bold = False
            run.italic = italic
        run.font.name = BODY_FONT
        run.font.size = size or BODY_SIZE


def build_table(doc, headers, rows, caption, widths=None):
    if caption:
        cap = doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(12)
        cap.paragraph_format.space_after = Pt(4)
        add_runs(cap, caption, size=Pt(9))
        for r in cap.runs:
            r.bold = False
        cap.runs[0].bold = True

    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.autofit = widths is None
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, h, size=Pt(8.5))
        for run in p.runs:
            run.bold = True
        shade(hdr[i], "EDEDED")
    for row in rows:
        cells = t.add_row().cells
        t.rows[-1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, str(v), size=Pt(8.5))
    if widths:
        t.autofit = False
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        t._tbl.tblPr.append(layout)
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def pct(k, n):
    return "%d%%" % round(100 * k / n)


def pct_ci(k, n):
    """Rate with a Wilson 95% interval, as '68% [58-77]'."""
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo, hi = max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))
    return "%d%% [%.0f-%.0f]" % (round(100 * p), lo, hi)


# ---------------------------------------------------------------- tables

def load_tables():
    rep = json.load(open(os.path.join(OUT, "repeats_shadow_raw.json"), encoding="utf-8"))
    dose = json.load(open(os.path.join(OUT, "dose_clean_raw.json"), encoding="utf-8"))
    lab = json.load(open(os.path.join(OUT, "label_dose_raw.json"), encoding="utf-8"))
    ss = json.load(open(os.path.join(OUT, "sample_size_raw.json"), encoding="utf-8"))
    c2 = json.load(open(os.path.join(OUT, "c2st_raw.json"), encoding="utf-8"))
    chx = json.load(open(os.path.join(OUT, "chexpert_dose_raw.json"), encoding="utf-8"))
    ops = json.load(open(os.path.join(OUT, "operator_harm.json"), encoding="utf-8"))
    ch = json.load(open(os.path.join(OUT, "cross_site_harm.json"), encoding="utf-8"))

    tables = []

    # 1 detection
    rows = []
    names = {"strong": "Acquisition, strong (gamma 0.70)",
             "mild": "Acquisition, mild (gamma 0.90)",
             "label": "Label prior 4.4% to 25%"}
    for key, label in names.items():
        cells = []
        for m in ["TAE", "BBSD", "JOINT"]:
            sel = [x for x in rep if x["method"] == m and x["regime"] == key]
            cells.append(pct_ci(sum(1 for x in sel if x["p"] is not None and x["p"] < 0.05), len(sel)))
        rows.append([label + " - one-shot"] + cells)
    for key, label in names.items():
        cells = []
        for m in ["TAE", "BBSD", "JOINT"]:
            sel = [x for x in rep if x["method"] == m and x["regime"] == key]
            cells.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
        rows.append([label + " - sequential"] + cells)
    fpr = []
    for m in ["TAE", "BBSD", "JOINT"]:
        sel = [x for x in rep if x["method"] == m and x["regime"] == "null"]
        fpr.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
    rows.append(["Null stream (false alarm)"] + fpr)
    tables.append(("Table 1. Detection and false-alarm rates over 100 replications, with Wilson 95% "
                   "intervals in brackets (leakage-free arm, shadow-calibrated, 10 windows of 150 images).",
                   ["Drift", "Input (TAE)", "Output (BBSD)", "Fused"], rows))

    # 2 gamma dose
    rows = []
    for g in sorted({x["gamma"] for x in dose}, reverse=True):
        cells = []
        for m in ["TAE", "BBSD"]:
            sel = [x for x in dose if x["method"] == m and x["gamma"] == g]
            cells.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
        rows.append(["%.2f" % g] + [cells[0], "", cells[1], ""])
    rows = [[r[0], r[1], "", r[2], ""] for r in rows]
    rows2 = []
    for g in sorted({x["gamma"] for x in dose}, reverse=True):
        cells = []
        for m in ["TAE", "BBSD"]:
            sel = [x for x in dose if x["method"] == m and x["gamma"] == g]
            cells.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
        rows2.append(["%.2f" % g, cells[0], cells[1]])
    tables.append(("Table 2. Acquisition dose-response (30 replications per level), Wilson 95% intervals; "
                   "alarm rate of the sequential monitor.",
                   ["gamma", "Input (TAE)", "Output (BBSD)"], rows2))

    # 3 label dose
    rows = []
    for pv in sorted({x["prevalence"] for x in lab}):
        cells = []
        for m in ["TAE", "BBSD"]:
            sel = [x for x in lab if x["method"] == m and abs(x["prevalence"] - pv) < 1e-9]
            cells.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
        rows.append(["%.2f" % pv, cells[0], cells[1]])
    tables.append(("Table 3. Label-prior dose-response (30 replications per level), Wilson 95% intervals; "
                   "alarm rate of the sequential monitor.",
                   ["Effusion prevalence", "Input (TAE)", "Output (BBSD)"], rows))

    # 4 sample size
    rows, seen = [], set()
    for x in ss:
        if x["config"] in seen:
            continue
        seen.add(x["config"])
        sel = [y for y in ss if y["config"] == x["config"]]
        cells = []
        for m in ["TAE", "BBSD"]:
            sub = [y for y in sel if y["method"] == m]
            cells.append("%s / %s" % (pct(sum(1 for y in sub if y["acq"]), len(sub)),
                                      pct(sum(1 for y in sub if y["label"]), len(sub))))
        rows.append([x["config"], str(x["total"]), cells[0], cells[1]])
    rows.append(["150 x 10 (drift-free)", "1500", "FPR " + pct(sum(1 for y in ss if y["method"] == "TAE" and y["null"] and y["win"] == 150 and y["n_win"] == 10), 30),
                 "FPR " + pct(sum(1 for y in ss if y["method"] == "BBSD" and y["null"] and y["win"] == 150 and y["n_win"] == 10), 30)])
    tables.append(("Table 4. Sample-size sensitivity (30 replications per configuration); "
                   "alarm rate on acquisition drift / label drift.",
                   ["Configuration", "Images", "Input (TAE)", "Output (BBSD)"], rows))

    # 5 baseline
    rows = []
    for stat, src in (("MMD", rep), ("C2ST", c2)):
        for m in ["TAE", "BBSD"]:
            cells = {}
            for r in ["strong", "mild", "label", "null"]:
                sel = [x for x in src if x["method"] == m]
                if sel and "regime" in sel[0]:
                    sub = [x for x in sel if x["regime"] == r]
                    cells[r] = pct(sum(1 for x in sub if x["alarm"] is not None), len(sub))
                else:
                    cells[r] = pct(sum(1 for x in sel if x[r]["alarm"] is not None), len(sel))
            rows.append([stat, m, cells["strong"], cells["mild"], cells["label"], cells["null"]])
    tables.append(("Table 5. Kernel MMD against a classifier two-sample test (C2ST) under "
                   "identical data, windows, calibration and threshold rule (30 replications).",
                   ["Statistic", "Channel", "Strong", "Mild", "Label prior", "FPR"], rows))

    # 6 chexpert
    rows = []
    for g in sorted({x["gamma"] for x in chx["records"]}, reverse=True):
        cells = []
        for m in ["TAE", "BBSD"]:
            sel = [x for x in chx["records"] if x["method"] == m and x["gamma"] == g]
            cells.append(pct_ci(sum(1 for x in sel if x["alarm"] is not None), len(sel)))
        rows.append(["%.2f" % g, cells[0], cells[1]])
    tables.append(("Table 6. Acquisition dose-response replicated at CheXpert (30 replications), Wilson 95% intervals; "
                   "alarm rate of the sequential monitor.",
                   ["gamma", "Input (TAE)", "Output (BBSD)"], rows))

    # 7 harm, with paired bootstrap intervals and no cross-channel comparison
    boot = json.load(open(os.path.join(OUT, "auroc_bootstrap.json"), encoding="utf-8"))
    bmap = {r["shift"]: r for r in boot["results"]}
    rows = []
    for op, label in (("jpeg", "JPEG q30"), ("down", "downsample"), ("blur", "blur"),
                      ("noise", "noise")):
        t = next(r for r in ops["records"] if r["operator"] == op and r["method"] == "TAE")
        b = bmap.get("op " + op)
        rows.append([label, "%.4f" % t["mmd2"],
                     "%+.4f" % b["delta"],
                     "%+.4f to %+.4f" % (b["lo"], b["hi"]) if b else "-"])
    ext = json.load(open(os.path.join(OUT, "gamma_extended.json"), encoding="utf-8"))["rows"]
    for r in sorted(ext, key=lambda z: -z["gamma"]):
        rows.append(["gamma %.2f" % r["gamma"], "%.4f" % r["mmd2"],
                     "%+.4f" % r["delta"], "%+.4f to %+.4f" % (r["lo"], r["hi"])])
    b = bmap.get("CheXpert (cross-site)")
    rows.append(["CheXpert (U-Zeros)", "%.4f" % chx["cross_site"]["TAE"]["mmd2"],
                 "%+.4f" % b["delta"], "%+.4f to %+.4f" % (b["lo"], b["hi"])])
    rows.append(["CheXpert (U-Ignore)", "%.4f" % chx["cross_site"]["TAE"]["mmd2"],
                 "-0.0572", "not bootstrapped"])
    tables.append(("Table 7. Drift distance does not rank harm. Every synthetic shift is applied "
                   "to the same 3,000 images, so the AUROC change is measured on identical "
                   "patients with a patient-level paired bootstrap (1,000 replicates). Only "
                   "within-channel distances are compared.",
                   ["Shift", "MMD^2 (input)", "Delta macro AUROC", "95% CI"], rows))

    # 8 chexpert label comparability
    chl = json.load(open(os.path.join(OUT, "chexpert_labels.json"), encoding="utf-8"))
    short = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly",
             "Effusion": "Pleural effusion", "Consolidation": "Consolidation",
             "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax"}
    rows = []
    for r in chl:
        rows.append([short[r["finding"]],
                     "%d (%.1f%%)" % (r["nih_pos"], 100 * r["nih_prev"]),
                     "%d (%.1f%%)" % (r["chx_pos_uz"], 100 * r["chx_prev_uz"]),
                     "%d (%.1f%%)" % (r["chx_pos_uo"], 100 * r["chx_prev_uo"]),
                     "%d" % r["chx_uncertain"],
                     "%.3f" % r["auroc_nih"], "%.3f" % r["auroc_uz"],
                     "-" if r["auroc_drop_uncertain"] is None else "%.3f" % r["auroc_drop_uncertain"]])
    tables.append(("Table 8. CheXpert label comparability. Positives and prevalence under "
                   "U-Zeros and U-Ones, the number of uncertain findings, and the cross-site "
                   "AUROC under each policy including dropping uncertain patients.",
                   ["Finding", "NIH pos (prev)", "CHX U0 (prev)", "CHX U1 (prev)", "Uncertain",
                    "AUROC NIH", "AUROC U0", "AUROC U-Ignore"], rows,
                   [3.7, 2.0, 2.0, 2.0, 1.4, 1.7, 1.5, 2.1]))

    # 9 prior shift metrics
    pri = json.load(open(os.path.join(OUT, "prior_shift_metrics.json"), encoding="utf-8"))
    rows = []
    for r in pri["rows"]:
        rows.append(["%.3f" % r["prevalence"], "%.3f" % r["auroc"], "%.3f" % r["auprc"],
                     "%.3f" % r["brier"], "%.3f" % r["sensitivity"], "%.3f" % r["specificity"],
                     "%.3f" % r["ppv"], "%.3f" % r["npv"]])
    tables.append(("Table 9. What label-prior shift changes. Scores are identical; only the "
                   "prevalence is reweighted. AUROC is invariant by construction, Brier score is not.",
                   ["Prevalence", "AUROC", "AUPRC", "Brier", "Sens", "Spec", "PPV", "NPV"], rows))

    # 10 model strength: per-finding AUROC and gamma harm by arm
    ms = json.load(open(os.path.join(OUT, "model_strength.json"), encoding="utf-8"))
    arms = list(ms["per_label"].keys())
    findings = sorted(ms["per_label"][arms[0]].items(), key=lambda kv: -(kv[1]["auc"] or 0))
    rows = []
    for name, info in findings:
        a2 = ms["per_label"][arms[1]].get(name, {}).get("auc")
        rows.append([name, str(info["pos"]),
                     "-" if info["auc"] is None else "%.3f" % info["auc"],
                     "-" if a2 is None else "%.3f" % a2])
    tables.append(("Table 10. Per-finding AUROC on the test split for both arms, and the gamma-"
                   "ladder harm measured on each. The macro is 0.706 for the frozen probe and "
                   "0.743 for the radiograph-pretrained arm; the stronger arm loses more under "
                   "the same operator.",
                   ["Finding", "Positives", "Frozen ImageNet", "CXR-pretrained"], rows,
                   [4.6, 2.0, 3.4, 3.4]))

    # 11 k sensitivity
    spc = json.load(open(os.path.join(OUT, "spc_experiment.json"), encoding="utf-8"))["part_b"]
    rows = []
    for m in ("TAE", "BBSD"):
        for kv in (0.25, 0.5, 1.0):
            sel = [r for r in spc if r["method"] == m and r["k"] == kv]
            acq = [r for r in sel if r["regime"] == "acquisition"]
            lab = [r for r in sel if r["regime"] == "label"]
            rows.append([m, "%.2f" % kv,
                         "%d/%d" % (sum(r["alarm"] for r in acq), len(acq)),
                         "%d/%d" % (sum(r["alarm"] for r in lab), len(lab))])
    tables.append(("Table 11. The CUSUM allowance k does not change the ordering. Alarm counts "
                   "over 30 replications, with the control limit recalibrated for each k.",
                   ["Channel", "k", "Acquisition gamma 0.90", "Label prior 25%"], rows))

    return tables


# ---------------------------------------------------------------- main

def main() -> None:
    doc = Document()

    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.4)
    sec.left_margin = sec.right_margin = Cm(2.3)
    page_number_footer(sec)

    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = BODY_SIZE
    style.paragraph_format.line_spacing = 1.15
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    raw = open(SRC, encoding="utf-8").read().splitlines()
    LIST = re.compile(r"^(\*|-|\d+\.)\s+")

    def is_special(s: str) -> bool:
        t = s.lstrip()
        return (not t) or t.startswith(("#", "|")) or t.strip() == "---"

    lines = []
    for ln in raw:
        if (lines and ln.strip() and not is_special(ln) and not is_special(lines[-1])
                and not LIST.match(ln.strip())):
            lines[-1] = lines[-1].rstrip() + " " + ln.strip()
        else:
            lines.append(ln)
    i = 0
    first_heading = True
    in_reviewer_section = False

    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        # ---- title
        if line.startswith("# ") and not line.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(10)
            run = p.add_run(line[2:].strip())
            run.bold = True
            run.font.size = Pt(19)
            run.font.name = BODY_FONT
            i += 1
            continue

        # ---- level 2 headings
        if line.startswith("## "):
            title = line[3:].strip()
            in_reviewer_section = title.lower().startswith("for reviewers")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(16)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(title)
            run.bold = True
            run.font.size = Pt(13)
            run.font.name = BODY_FONT
            i += 1
            continue

        # ---- level 3 headings
        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(line[4:].strip())
            run.bold = True
            run.italic = True
            run.font.size = Pt(11.5)
            run.font.name = BODY_FONT
            i += 1
            continue

        # ---- tables in the markdown
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [[c.strip().replace("\u0000", "|")
                     for c in r.strip().replace("\\|", "\u0000").strip("|").split("|")]
                    for r in block]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            if not rows:
                continue
            build_table(doc, rows[0], rows[1:], "")
            doc.paragraphs[-1].paragraph_format.space_before = Pt(0)
            continue

        # ---- figure citations: insert the image here
        m = re.match(r"^\*\*Fig\. (\d)\*\*(.*)$", line.strip())
        if m and int(m.group(1)) in FIGURES:
            n = int(m.group(1))
            fname, caption = FIGURES[n]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(os.path.join(FIGS, fname), width=Inches(6.1))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            cap.paragraph_format.space_after = Pt(12)
            add_runs(cap, f"**Figure {n}.** {caption}", size=CAPTION_SIZE)
            i += 1
            continue

        # ---- lists
        if LIST.match(line.strip()):
            text = re.sub(r"^(\*|-|\d+\.)\s+", "", line.strip())
            p = doc.add_paragraph(style="List Number" if line.strip()[0].isdigit() else "List Bullet")
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.left_indent = Cm(0.8)
            add_runs(p, text)
            i += 1
            continue

        # ---- ordinary paragraph
        text = line.strip()
        if text.startswith("> "):
            text = text[2:].strip()
        p = doc.add_paragraph()
        add_runs(p, text)
        i += 1

    # ---- tables appendix
    doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run("Tables")
    run.bold = True
    run.font.size = Pt(13)
    run.font.name = BODY_FONT
    for item in load_tables():
        caption, headers, rows = item[0], item[1], item[2]
        widths = item[3] if len(item) > 3 else None
        build_table(doc, headers, rows, caption, widths)

    doc.save(DEST)
    print("wrote", DEST)


if __name__ == "__main__":
    main()
