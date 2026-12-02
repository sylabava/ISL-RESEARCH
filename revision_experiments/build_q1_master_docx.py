r"""
Build One Master Landscape A4 Analysis Word Document (.docx) Merging ALL Experiments,
Tables (1 through 6), Holm-Bonferroni Paired Significance Tests, Complexity Profiles,
and 300-DPI Figures:
  Output: C:\Users\SYLA\Desktop\RESEARCH\Q1_Master_Complete_Experiments_and_Tables_Report.docx

Contents (3,470 verified multi-seed GPU cells across ISL & ASL):
  - Cover Banner & Executive Synthesis (4 Scientific Laws + Deployment Matrix)
  - Section 1 — Table 1: CNN Backbones Alone (Mendeley ISL, 4 models, 240 cells)
  - Section 2 — Tables 2A & 2B: Vision Transformer Backbones Alone (Mendeley ISL, 8 models, 480 cells)
  - Section 3 — Tables 3.0 & 3A–3E: Conv4 + All 8 Transformers x 3 Fusions (Mendeley ISL, 24 models, 1,440 cells)
  - Section 4 — Tables 4A, 4B, 4C: Matched-Budget 1.50 M Edge Gate Ablation (DuoGen-STAG vs Channel/Scalar/PAGF, 360 cells + Profile + Holm-Bonferroni & Wilcoxon Significance)
  - Section 5 — Tables 5.0, 5A, 5B, 5C: Cross-Dataset Validation on ASL Dataset A (14 models, 840 cells)
  - Section 6 — Tables 6A & 6B: 11-Fold Cross-Language LOSO (6-Fold Sanitized ISL + 5-Fold ASL, 110 cells)
  - Section 7 — Embedded 300-DPI Figures (Dual-Dataset Pareto Frontier + 7x7 STAG Spatial Gate Heatmaps)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

OUT_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\REVIEW1\experiments\revision_outputs")
FIG_DIR = Path(r"C:\Users\SYLA\Desktop\RESEARCH\Q1_Figures")
DEST_DOCX = Path(r"C:\Users\SYLA\Desktop\RESEARCH\Q1_Master_Complete_Experiments_and_Tables_Report.docx")

# Load all verified CSVs
t4 = pd.read_csv(OUT_DIR / "jei_table4_cross_signer_multiseed.csv")
t5 = pd.read_csv(OUT_DIR / "jei_cross_signer_5way_all_metalearners.csv")
t6 = pd.read_csv(OUT_DIR / "jei_table6_protonet_unseen_multiseed.csv")
c12 = pd.read_csv(OUT_DIR / "complete_table1_table2_cnn_vit.csv")
u3 = pd.read_csv(OUT_DIR / "jei_unified_vit_vs_resnet12_3way_kshot.csv")
sim_tr = pd.read_csv(OUT_DIR / "simultaneous_all_transformers_nk.csv")
cs_uc_tr = pd.read_csv(OUT_DIR / "table2_all_transformers_cs_uc_nk.csv")

ef = pd.read_csv(OUT_DIR / "edge_conv4_transformer_fusion_nk.csv")
ef["CNN"] = "conv4"
ef["Transformer"] = ef["Pair"].str.replace("conv4+", "", regex=False)
rem = pd.read_csv(OUT_DIR / "conv4_remaining6_transformers_all3_fusions_nk.csv")
keep_c = ["Goal", "Split", "CNN", "Transformer", "Pair", "Fusion", "N", "K", "Test_Mean", "Test_Std", "Test_CI95", "N_Episodes"]
df_f3 = pd.concat([ef[keep_c], rem[keep_c]], ignore_index=True)

pagf_sm = pd.read_csv(OUT_DIR / "duogen_pagf_ablation_summary.csv")
pagf_prof = pd.read_csv(OUT_DIR / "duogen_pagf_profile.csv")
pagf_ep = pd.read_csv(OUT_DIR / "duogen_pagf_paired_episodes_primary.csv")
asl_df = pd.read_csv(OUT_DIR / "asl_pugeault_q1_validation_nk.csv")
loso_df = pd.read_csv(OUT_DIR / "q1_loso_isl6_asl5_winners.csv")

COLS = [(2,1),(2,5),(2,10),(2,20),(3,1),(3,5),(3,10),(3,20),(5,1),(5,5),(5,10),(5,20)]
COL_LABELS = [f"{n}w-{k}s" for n, k in COLS]

# ---- Styling Helpers ----
NAVY = RGBColor(0x1F, 0x4E, 0x79)
GREEN_TXT = RGBColor(0x1E, 0x56, 0x31)
RED_TXT = RGBColor(0x9C, 0x00, 0x06)
GRAY_TXT = RGBColor(0x4A, 0x4A, 0x4A)

def set_shading(cell, fill_hex):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_margins(cell, top=22, bottom=22, left=22, right=22):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for k, v in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)

def set_borders(table, color="BFBFBF"):
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1F4E79"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F4E79"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'</w:tblBorders>'
    ))

def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

def set_cant_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

def add_field(run, field_text):
    fldBegin = OxmlElement("w:fldChar"); fldBegin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = field_text
    fldSep = OxmlElement("w:fldChar"); fldSep.set(qn("w:fldCharType"), "separate")
    fldEnd = OxmlElement("w:fldChar"); fldEnd.set(qn("w:fldCharType"), "end")
    run._r.append(fldBegin); run._r.append(instr); run._r.append(fldSep); run._r.append(fldEnd)

def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run("Q1 Master Experimental & Ablation Report (Mendeley ISL V2 & ASL Dataset A)   |   Page ")
    r1.font.name = "Calibri"; r1.font.size = Pt(7.8); r1.font.color.rgb = GRAY_TXT
    r_pg = p.add_run(); r_pg.font.name = "Calibri"; r_pg.font.size = Pt(7.8); r_pg.font.color.rgb = GRAY_TXT
    add_field(r_pg, " PAGE ")
    r2 = p.add_run(" of ")
    r2.font.name = "Calibri"; r2.font.size = Pt(7.8); r2.font.color.rgb = GRAY_TXT
    r_num = p.add_run(); r_num.font.name = "Calibri"; r_num.font.size = Pt(7.8); r_num.font.color.rgb = GRAY_TXT
    add_field(r_num, " NUMPAGES ")

def add_sec_heading(doc, text, level=1, page_break=True):
    if page_break:
        doc.add_page_break()
    h = doc.add_heading(text, level=level)
    h.paragraph_format.space_before = Pt(4 if level == 1 else 6)
    h.paragraph_format.space_after = Pt(2)
    for r in h.runs:
        r.font.name = "Calibri"
        r.font.color.rgb = NAVY
        r.font.size = Pt(12.5 if level == 1 else 10.5)
    return h

def add_note(doc, text, space_before=0, space_after=4):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    for r in p.runs:
        r.font.name = "Calibri"
        r.font.size = Pt(8.0)
        r.font.italic = True
        r.font.color.rgb = GRAY_TXT

def add_bullets(doc, items, font_pt=8.6):
    for lead, body in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2.5)
        r1 = p.add_run(lead); r1.bold = True; r1.font.name = "Calibri"; r1.font.size = Pt(font_pt)
        r2 = p.add_run(body); r2.font.name = "Calibri"; r2.font.size = Pt(font_pt)

def holm_bonferroni(pvals):
    """Exact step-down Holm-Bonferroni adjustment for a list/array of p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj

def add_generic_table(doc, headers, rows_data, col_widths=None, font_pt=7.5, highlight_cols=None, center_from=1):
    tbl = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_borders(tbl)
    hdr = tbl.rows[0]; set_repeat_header(hdr)
    for ci, txt in enumerate(headers):
        cell = hdr.cells[ci]
        if col_widths: cell.width = Inches(col_widths[ci])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_shading(cell, "1F4E79"); set_margins(cell, 32, 32, 22, 22)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < center_from else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
        r = p.add_run(txt); r.bold = True; r.font.name = "Calibri"; r.font.size = Pt(font_pt + 0.3); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for ri, rvals in enumerate(rows_data):
        row = tbl.rows[1 + ri]; set_cant_split(row)
        bg = "F2F6FA" if ri % 2 == 1 else "FFFFFF"
        for ci, val in enumerate(rvals):
            cell = row.cells[ci]
            if col_widths: cell.width = Inches(col_widths[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            style_tag = None
            if isinstance(val, tuple):
                txt, style_tag = val
            else:
                txt = str(val)
            if highlight_cols and ci in highlight_cols:
                set_shading(cell, "E2EFDA")
            elif style_tag is True or style_tag == "green":
                set_shading(cell, "C6E0B4")
            elif style_tag == "red":
                set_shading(cell, "FFC7CE")
            else:
                set_shading(cell, bg)
            set_margins(cell, 22, 22, 20, 20)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < center_from else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
            r = p.add_run(txt); r.font.name = "Calibri"; r.font.size = Pt(font_pt)
            if ci == 0 or style_tag in (True, "green", "red"):
                r.bold = True
            if style_tag is True or style_tag == "green":
                r.font.color.rgb = GREEN_TXT
            elif style_tag == "red":
                r.font.color.rgb = RED_TXT
    return tbl

def add_nk_matrix_table(doc, headers_left, left_widths, records, font_pt=6.3):
    """Renders a 12-column N x K Mean ± Std Dev matrix table with green-bolded column winners."""
    num_left = len(headers_left)
    rem_w = 10.95 - sum(left_widths)
    nk_w = rem_w / len(COLS)
    col_widths = left_widths + [nk_w] * len(COLS)

    tbl = doc.add_table(rows=1 + len(records), cols=num_left + len(COLS))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER; tbl.autofit = False; set_borders(tbl)
    hdr = tbl.rows[0]; set_repeat_header(hdr)
    for ci, txt in enumerate(headers_left + COL_LABELS):
        cell = hdr.cells[ci]; cell.width = Inches(col_widths[ci]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_shading(cell, "1F4E79"); set_margins(cell, 32, 32, 18, 18)
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci < num_left else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
        r = p.add_run(txt); r.bold = True; r.font.name = "Calibri"; r.font.size = Pt(font_pt + 0.4); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for ri, rec in enumerate(records):
        row = tbl.rows[1 + ri]; set_cant_split(row)
        bg = "F2F6FA" if rec["band"] % 2 == 1 else "FFFFFF"
        for li, ltxt in enumerate(rec["left"]):
            cell = row.cells[li]; cell.width = Inches(col_widths[li]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_shading(cell, bg); set_margins(cell, 20, 20, 22, 16)
            p = cell.paragraphs[0]; p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
            r = p.add_run(ltxt); r.font.name = "Calibri"; r.font.size = Pt(font_pt)
            if li == 0:
                r.bold = True; r.font.color.rgb = NAVY
            elif li == 1:
                r.bold = rec.get("bold_col1", True)
        for j, (val_str, is_best) in enumerate(rec["cells"]):
            cell = row.cells[num_left + j]; cell.width = Inches(col_widths[num_left + j]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_shading(cell, "C6E0B4" if is_best else bg); set_margins(cell, 20, 20, 12, 12)
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val_str); r.font.name = "Calibri"; r.font.size = Pt(font_pt)
            if is_best:
                r.bold = True; r.font.color.rgb = GREEN_TXT
    return tbl

def to_map(df, cond):
    sub = df[cond]
    return {(int(r["N"]), int(r["K"])): (float(r["Test_Mean"]), float(r["Test_Std"])) for _, r in sub.iterrows()}

# =====================================================================
# CREATE MASTER LANDSCAPE A4 DOCUMENT
# =====================================================================
doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Inches(11.69), Inches(8.27)
sec.left_margin = sec.right_margin = Inches(0.37)
sec.top_margin = Inches(0.38)
sec.bottom_margin = Inches(0.42)
sec.footer_distance = Inches(0.18)
add_page_number_footer(sec)

# ---- COVER / PAGE 1: EXECUTIVE SYNTHESIS ----
tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER; tp.paragraph_format.space_after = Pt(2)
r = tp.add_run("MASTER RESEARCH REPORT: COMPLETE FEW-SHOT SIGN LANGUAGE EXPERIMENTS & ABLATION TABLES")
r.bold = True; r.font.name = "Calibri"; r.font.size = Pt(14.5); r.font.color.rgb = NAVY

sp = doc.add_paragraph(); sp.alignment = WD_ALIGN_PARAGRAPH.CENTER; sp.paragraph_format.space_after = Pt(5)
rs = sp.add_run(
    "Datasets: Mendeley ISL Real-Life Words V2 (18,000 imgs, 20 words, 6 signers) & ASL Finger Spelling Dataset A (65,774 RGB / 18,000 strided imgs, 24 letters, 5 signers)\n"
    "Protocols: Unseen Signer (CS) | Unseen Class (UC) | Simultaneous Doubly-Disjoint (Same-Signer & Zero-Shortcut Cross-Signer Enrollment) | 11-Fold LOSO\n"
    "Total Verified Multi-Seed Evaluations: 3,470 Cells | N ∈ {2, 3, 5} × K ∈ {1, 5, 10, 20} | 3 Seeds {42, 100, 2024} | Exact Mean ± Std Dev (%)"
)
rs.font.name = "Calibri"; rs.font.size = Pt(8.3); rs.font.color.rgb = GRAY_TXT

add_sec_heading(doc, "Executive Overview: Master Cross-Family & Cross-Dataset Synthesis", level=1, page_break=False)
exec_headers = ["Deployment Tier / Family", "Winning Architecture", "Params", "CPU FPS", "ISL 60-Cell Avg", "ASL 60-Cell Avg", "ISL 6-Fold LOSO (5w)", "ASL 5-Fold LOSO (5w)"]
exec_rows = [
    ["Server Peak Accuracy (GPU)",    "Conv4 + ViT-B/16 (Weighted Score)",          "85.91 M", "~10",  ("93.38%", True), "88.28%",           "99.49±0.51%", "97.06±0.83%"],
    ["Standalone Flagship (GPU)",     "ViT-B/16 (ImageNet-1K)",                     "85.80 M", "~11",  "92.23%",         ("90.73%", True),   ("99.64±0.32%", True), ("98.06±0.65%", True)],
    ["Compact GPU (~3× Smaller)",     "Conv4 + Swin-T (Weighted Score) / Swin-T",   "27.63 M", "~19",  "90.93%",         "90.61% / 90.63%",  "—",           "—"],
    ["Full-Scene Edge Winner (CPU)",  "DuoGen-STAG (Conv4+LiteFormer SpatialGate)", "1.497 M", "247.6",("88.55%", True), "80.12% (94.3% CS)",("95.80±2.77%", True), ("90.23±3.11%", True)],
    ["Cropped-Hand Edge Winner (CPU)","Conv4 + ISLLiteFormer (Channel Gated)†",     "1.498 M", "236.7","86.69% (87.13%†)",("81.61%", True),  "94.50±3.76%", "88.68±4.10%"],
    ["CNN Baseline (High Capacity)",  "ResNet-12 (Scratch)",                        "12.42 M", "~180", "84.34%",         "80.91%",           "—",           "—"],
    ["Ultra-Micro Edge / MCU",        "Conv4 (Scratch)",                            "0.113 M", ">350", "87.15%",         "78.60%",           "94.13±4.36%", "82.95±5.02%"],
]
add_generic_table(doc, exec_headers, exec_rows, col_widths=[1.82, 2.48, 0.70, 0.68, 1.25, 1.32, 1.35, 1.35], font_pt=7.4, center_from=2)
add_note(doc, "† Channel Gated scores 86.69% in Table 3's 24-model fusion sweep and 87.13% in Table 4's controlled matched-budget paired-episode ablation (0.44 pp stochastic inter-run variance); DuoGen-STAG (88.55%) beats the exact paired Channel control by +1.42 pp.", space_before=2, space_after=3)

add_sec_heading(doc, "Four Core Scientific Laws Established Across Both Sign Languages", level=2, page_break=False)
add_bullets(doc, [
    ("1. Inverse-Depth CNN Law (Table 1): ",
     "On full-scene ISL, Conv4 (0.11 M, 87.15%) > ResNet-12 (12.4 M, 84.34%) > ResNet-18 (78.73%) > ResNet-34 (75.45%). Deeper CNNs overfit signer backgrounds; ResNet-12 only edges Conv4 on complex unseen classes (5w UC & ASL 24-letter crops, 80.91% vs 78.60%)."),
    ("2. Pretraining-Symmetry Fusion Law & Branch-Gap Boundary Condition (Table 3 & 5): ",
     "On Mendeley ISL, Weighted Score Fusion wins 5/5 ImageNet-pretrained Conv4+Transformer pairs (+3.20 to +8.75 pp over runner-up) by preserving the pretrained hypersphere, whereas Gated Fusion wins 3/3 scratch pairs (both branches co-adapt at lr=1e-3). On tight hand-cropped ASL, Conv4+Swin-T (Score) remains top-3 (90.61% vs 89.94% Gated), while for Conv4+ViT-B/16 where Conv4 trails ViT-B/16 by 12.13 pp (78.60% vs 90.73%), adaptive Gated fusion (89.22%, +4.08 pp on 5w-10s D→E) avoids fixed Score dilution (88.28%)."),
    ("3. Pre-Pooling Spatial Token Alignment (DuoGen-STAG) vs. PAGF Overfitting (Tables 4, 5 & 6): ",
     "At identical 1.50 M parameters, 7×7 spatial gating (DuoGen-STAG, 247.6 FPS CPU) beats Channel/Scalar/Prototype gating on full-scene ISL (+5.67 pp 3w-10s UC, p_holm=3.6×10⁻¹¹; 66.82% 5w-10s U6→U5 beating 85.8 M ViT-B/16) and achieves #1 edge LOSO mean with lowest cross-signer variance on BOTH languages (outperforming ChannelGated on 9/11 folds and Conv4 on 10/11 folds at 5w-10s). Conversely, prototype-conditioned gating (PAGF) fails identically on BOTH languages under zero-shortcut cross-signer enrollment (-10.37 pp ISL U6→U5, -12.89 pp ASL E→D)."),
    ("4. Scene-Geometry Cross-Language Rule (Tables 5, 6 & Fig. 2): ",
     "Full-scene ISL favors Spatial_Gated (suppresses background clutter without mask supervision: Center G=0.684 vs Border G=0.611) and Conv4+ViT Score Fusion (93.38%); pre-cropped hand-only ASL favors Spatial_Gated on CS (94.26%), UC (86.09%), and 5-Fold LOSO (90.23% vs 88.68% Channel, 82.95% Conv4), while Channel_Gated provides translation invariance under tight crop shifts (D↔E)."),
], font_pt=8.3)

# =====================================================================
# SECTION 1 — TABLE 1: CNN BACKBONES ALONE (240 CELLS)
# =====================================================================
add_sec_heading(doc, "Section 1 — Table 1: CNN Backbones Alone on Mendeley ISL (4 Models, 240/240 Cells, Mean ± Std %)")
add_note(doc, "ProtoNet (84×84), 3 seeds {42, 100, 2024}, 105 episodes/cell on Unseen Signer & Unseen Class, 150 episodes/cell on Simultaneous Doubly-Disjoint splits. Green bold = best CNN per column.")

CNN_BBS = [("conv4", "Conv4 (0.11M)"), ("resnet12", "ResNet-12 (12.4M)"), ("resnet18", "ResNet-18 (11.2M)"), ("resnet34", "ResNet-34 (21.3M)")]
T1_GOALS = [
    ("Unseen Signer (U6)",       lambda b: {**to_map(t4, (t4.Method=="ProtoNet")&(t4.Backbone==b)), **to_map(t5, (t5.Method=="ProtoNet")&(t5.Backbone==b))}),
    ("Unseen Class (All 6)",     lambda b: {**to_map(t6, (t6.Method=="ProtoNet")&(t6.Backbone==b)), **to_map(c12, (c12.Block=="B2A_uc5_cnn")&(c12.Backbone==b))}),
    ("Simultaneous — Same (U6)", lambda b: to_map(c12, (c12.Goal=="simultaneous_same_u6")&(c12.Backbone==b))),
    ("Simultaneous — U5→U6",     lambda b: to_map(c12, (c12.Goal=="simultaneous_cross_u5_to_u6")&(c12.Backbone==b))),
    ("Simultaneous — U6→U5",     lambda b: to_map(c12, (c12.Goal=="simultaneous_cross_u6_to_u5")&(c12.Backbone==b))),
]
t1_recs = []
for gi, (glbl, gfn) in enumerate(T1_GOALS):
    maps = [gfn(b) for b, _ in CNN_BBS]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, (b, bn) in enumerate(CNN_BBS):
        t1_recs.append({"band": gi, "left": [glbl if i == 0 else "", bn], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["Recognition Goal", "CNN Backbone"], [1.45, 1.30], t1_recs, font_pt=6.7)

# =====================================================================
# SECTION 2 — TABLES 2A & 2B: ALL 8 VISION TRANSFORMERS ALONE (480 CELLS)
# =====================================================================
TR_BBS = [
    ("vit_b_16", "ViT-B/16 (85.8M, IN-1K)"),
    ("swin_t", "Swin-T (27.5M, IN-1K)"),
    ("vit_b_32", "ViT-B/32 (87.5M, IN-1K)"),
    ("maxvit_t", "MaxViT-T (30.1M, IN-1K)"),
    ("swin_v2_t", "SwinV2-T (27.6M, IN-1K)"),
    ("isl_liteformer", "ISLLiteFormer (1.32M, Scr)"),
    ("isl_mobile_hybrid", "ISLMobileHybrid (0.51M, Scr)"),
    ("vit_tiny_scratch", "ViT-Tiny Scratch (1.97M, Scr)"),
]
def get_t2_map(gkey, bb):
    if bb == "vit_b_16":
        if gkey == "cross_signer":
            return {**to_map(c12, (c12.Block=="B3A_cs23_vit")&(c12.Backbone=="vit_b_16")), **to_map(t5, (t5.Method=="ProtoNet")&(t5.Backbone=="vit_b_16"))}
        if gkey == "unseen_class":
            return {**to_map(c12, (c12.Block=="B3B_uc2_vit")&(c12.Backbone=="vit_b_16")), **to_map(u3, u3.Backbone=="ViT-B/16"), **to_map(c12, (c12.Block=="B3C_uc5_vit")&(c12.Backbone=="vit_b_16"))}
        return to_map(c12, (c12.Goal==gkey)&(c12.Backbone=="vit_b_16"))
    if gkey in ("cross_signer", "unseen_class"):
        return to_map(cs_uc_tr, (cs_uc_tr.Goal==gkey)&(cs_uc_tr.Backbone==bb))
    return to_map(sim_tr, (sim_tr.Goal==gkey)&(sim_tr.Backbone==bb))

GOALS_5 = [
    ("Unseen Signer (U6)",       "cross_signer"),
    ("Unseen Class (All 6)",     "unseen_class"),
    ("Simultaneous — Same (U6)", "simultaneous_same_u6"),
    ("Simultaneous — U5→U6",     "simultaneous_cross_u5_to_u6"),
    ("Simultaneous — U6→U5",     "simultaneous_cross_u6_to_u5"),
]

add_sec_heading(doc, "Section 2 — Table 2A: Vision Transformer Backbones Alone on Mendeley ISL — CS, UC & Sim Same (288 Cells)")
add_note(doc, "ProtoNet across 5 ImageNet-1K pretrained Transformers (224×224) and 3 scratch/edge Transformers (112×112–224×224), 3 seeds {42, 100, 2024}, 105–150 episodes/cell. Green bold = best Transformer per column.")
t2a_recs = []
for gi, (glbl, gkey) in enumerate(GOALS_5[:3]):
    maps = [get_t2_map(gkey, b) for b, _ in TR_BBS]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, (b, bn) in enumerate(TR_BBS):
        t2a_recs.append({"band": gi, "left": [glbl if i == 0 else "", bn], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["Recognition Goal", "Transformer Backbone"], [1.32, 1.68], t2a_recs, font_pt=6.1)

add_sec_heading(doc, "Table 2B: Vision Transformer Backbones Alone on Mendeley ISL — Zero-Shortcut Cross-Signer Sim (192 Cells)", level=2, page_break=True)
add_note(doc, "Continuation of Table 2 (Simultaneous Doubly-Disjoint Cross-Signer Enrollment: U5→U6 and U6→U5; zero signer/class/frame overlap).")
t2b_recs = []
for gi, (glbl, gkey) in enumerate(GOALS_5[3:]):
    maps = [get_t2_map(gkey, b) for b, _ in TR_BBS]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, (b, bn) in enumerate(TR_BBS):
        t2b_recs.append({"band": gi, "left": [glbl if i == 0 else "", bn], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["Recognition Goal", "Transformer Backbone"], [1.32, 1.68], t2b_recs, font_pt=6.2)

# =====================================================================
# SECTION 3 — TABLE 3: CONV4 + ALL 8 TRANSFORMERS x 3 FUSIONS (1,440 CELLS)
# =====================================================================
add_sec_heading(doc, "Section 3 — Table 3.0: Pretraining-Symmetry Fusion Law Summary (Conv4 × 8 Transformers × 3 Fusions, 1,440 Cells)")
add_note(doc, "60-cell overall accuracy averages across all 24 Conv4 + Transformer dual-backbone models. 5/5 ImageNet-pretrained Transformers win with Weighted Score Fusion; 3/3 Scratch Transformers win with Gated Fusion.")

piv_f3 = df_f3.pivot_table(index=["Transformer", "Fusion"], columns="Goal", values="Test_Mean", aggfunc="mean")
piv_f3["Avg"] = piv_f3.mean(axis=1)
TR_META = [
    ("vit_b_16", "ViT-B/16", "IN-1K"), ("vit_b_32", "ViT-B/32", "IN-1K"), ("swin_t", "Swin-T", "IN-1K"),
    ("swin_v2_t", "SwinV2-T", "IN-1K"), ("maxvit_t", "MaxViT-T", "IN-1K"), ("isl_liteformer", "ISLLiteFormer", "Scratch"),
    ("isl_mobile_hybrid", "ISLMobileHybrid", "Scratch"), ("vit_tiny_scratch", "ViT-Tiny Scratch", "Scratch"),
]
f3_sum_rows = []
for tk, tl, pt in TR_META:
    sub = piv_f3.loc[tk]
    sc, gt, cc = sub.loc["score","Avg"], sub.loc["gated","Avg"], sub.loc["concat","Avg"]
    bf = sub["Avg"].idxmax()
    bl = {"score":"Weighted Score","gated":"Gated","concat":"Concat"}[bf]
    s10 = df_f3[(df_f3.Transformer==tk)&(df_f3.Fusion==bf)&(df_f3.K==10)]
    cs5 = s10[(s10.Goal=="cross_signer")&(s10.N==5)].iloc[0]
    uc3 = s10[(s10.Goal=="unseen_class")&(s10.N==3)].iloc[0]
    u56 = s10[(s10.Goal=="simultaneous_cross_u5_to_u6")&(s10.N==5)].iloc[0]
    u65 = s10[(s10.Goal=="simultaneous_cross_u6_to_u5")&(s10.N==5)].iloc[0]
    f3_sum_rows.append([
        f"Conv4 + {tl}", pt,
        (f"{sc:.2f}%", bf=="score"), (f"{gt:.2f}%", bf=="gated"), (f"{cc:.2f}%", bf=="concat"),
        (bl, True),
        f"{cs5.Test_Mean:.2f}±{cs5.Test_Std:.2f}", f"{uc3.Test_Mean:.2f}±{uc3.Test_Std:.2f}", f"{u56.Test_Mean:.2f} / {u65.Test_Mean:.2f}",
    ])
add_generic_table(
    doc,
    ["Conv4 + Transformer", "Pretrain", "Score (60-Avg)", "Gated (60-Avg)", "Concat (60-Avg)", "Winning Fusion", "Best CS 5w-10s", "Best UC 3w-10s", "Best Sim 5w-10s (U56 / U65)"],
    f3_sum_rows, col_widths=[1.70, 0.72, 1.05, 1.05, 1.05, 1.25, 1.25, 1.25, 1.63], font_pt=7.6, center_from=1,
)
add_sec_heading(doc, "Key Analytical Takeaways from the 24-Model Conv4 × Transformer Sweep", level=2, page_break=False)
add_bullets(doc, [
    ("Peak Server Synergy (Conv4 + ViT-B/16 Score = 93.38%): ",
     "Outperforms Concat (84.63%) by +8.75 pp, Gated (82.92%) by +10.45 pp, and standalone ViT-B/16 (92.23%) by +1.15 pp overall — reaching 100.00% on 3w-10s U5→U6 and 71.09% on 5w-10s U6→U5 (+7.27 pp over standalone ViT-B/16's 63.82%)."),
    ("Architectural Redundancy Proof (Conv4 + MaxViT-T = 87.65% vs. Standalone MaxViT-T = 87.65%): ",
     "Adding Conv4 to MaxViT-T yields exactly 0.00 pp overall gain because MaxViT already integrates MBConv local convolutional blocks internally — confirming that fusion gains come strictly from local-vs-global inductive complementarity."),
    ("Scratch Co-Adaptation Rule (3/3 Gated Wins): ",
     "When both Conv4 and the lightweight Transformer train from scratch at matched lr=1e-3, feature-level Gated fusion outperforms late Score fusion (+1.78 pp on ISLLiteFormer, +3.32 pp on ISLMobileHybrid) and even rescues ViT-Tiny Scratch from 51.97% standalone to 84.39% (+32.42 pp)."),
], font_pt=8.4)

FUSION_META = [("score", "Weighted Score"), ("gated", "Gated"), ("concat", "Concat")]
for idx_g, (glbl, gkey) in enumerate(GOALS_5):
    add_sec_heading(doc, f"Table 3{chr(65+idx_g)}: Conv4 + All 8 Transformers × 3 Fusions — {glbl} (Mean ± Std %)", level=2, page_break=True)
    sub_g = df_f3[df_f3.Goal == gkey]
    best_c = {c: sub_g[(sub_g.N==c[0])&(sub_g.K==c[1])]["Test_Mean"].max() for c in COLS}
    recs = []
    for ti, (tk, tl, pt) in enumerate(TR_META):
        for fi, (fk, fl) in enumerate(FUSION_META):
            m = to_map(sub_g, (sub_g.Transformer==tk)&(sub_g.Fusion==fk))
            recs.append({
                "band": ti,
                "left": [f"Conv4 + {tl} ({pt})" if fi == 0 else "", fl],
                "bold_col1": (fk == "score"),
                "cells": [(f"{m[c][0]:.2f}±{m[c][1]:.2f}", m[c][0] == best_c[c]) for c in COLS],
            })
    add_nk_matrix_table(doc, ["Conv4 + Transformer", "Fusion"], [1.65, 0.90], recs, font_pt=6.1)

# =====================================================================
# SECTION 4 — TABLE 4: MATCHED-BUDGET 1.50 M EDGE GATE ABLATION (360 CELLS)
# =====================================================================
add_sec_heading(doc, "Section 4 — Table 4: Matched-Budget (~1.50 M) Edge Gate Design Ablation (DuoGen-STAG vs. Channel / Scalar / PAGF)")
add_note(doc, "Controlled comparison of 6 Conv4 + ISLLiteFormer gating mechanisms (~1.46–1.50 M params) trained and evaluated on identical paired episodes (3 seeds {42, 100, 2024}).")

add_sec_heading(doc, "Table 4A: Complexity Profile & 60-Cell Accuracy Leaderboard (~1.50 M Matched Parameter Budget)", level=2, page_break=False)
piv_p = pagf_sm.pivot_table(index="Variant", columns="Goal", values="Test_Mean", aggfunc="mean")
piv_p["Avg60"] = piv_p.mean(axis=1)
t4a_rows = []
for _, pr in pagf_prof.iterrows():
    v = pr["Variant"]
    r_p = piv_p.loc[v]
    is_w = (v == "Spatial_Gated")
    t4a_rows.append([
        v, f"{pr['Params_Exact']:,}", f"{pr['GFLOPs_per_Img']:.4f}", f"{pr['CPU_FPS']:.1f}", f"{pr['GPU_FPS']:.0f}",
        f"{r_p['cross_signer']:.2f}%", f"{r_p['unseen_class']:.2f}%", f"{r_p['simultaneous_same_u6']:.2f}%",
        f"{r_p['simultaneous_cross_u5_to_u6']:.2f}%", f"{r_p['simultaneous_cross_u6_to_u5']:.2f}%", (f"{r_p['Avg60']:.2f}%", is_w),
    ])
t4a_rows.sort(key=lambda x: float(x[-1][0].replace("%","")), reverse=True)
add_generic_table(
    doc,
    ["Variant (~1.50 M)", "Exact Params", "GFLOPs/Img", "CPU FPS", "GPU FPS", "CS Avg", "UC Avg", "Sim U6", "Sim U5→U6", "Sim U6→U5", "60-Cell Avg"],
    t4a_rows, col_widths=[1.75, 0.90, 0.85, 0.72, 0.72, 0.95, 0.95, 0.95, 1.02, 1.02, 1.12], font_pt=7.3, center_from=1,
)
add_note(doc, "Note: Channel_Feature_Gated achieves 87.13% under this paired-episode controlled run (vs. 86.69% in Table 3's independent fusion sweep, Δ=0.44 pp). DuoGen-STAG (Spatial_Gated, 88.55%) beats this exact paired control by +1.42 pp while running faster on both CPU (247.6 FPS) and GPU (3,309 FPS).", space_before=2, space_after=3)

# Table 4B: Paired Significance with Holm-Bonferroni Adjustment & Wilcoxon check
add_sec_heading(doc, "Table 4B: Paired Statistical Significance at K=10 (Holm-Bonferroni Adjusted Across 10 Benchmarks vs. Channel Baseline)", level=2, page_break=False)
GOAL_PRETTY = [
    ("cross_signer",                "Unseen Signer (U6)"),
    ("unseen_class",                "Unseen Class (All 6)"),
    ("simultaneous_same_u6",        "Simultaneous — Same (U6)"),
    ("simultaneous_cross_u5_to_u6", "Simultaneous — U5→U6"),
    ("simultaneous_cross_u6_to_u5", "Simultaneous — U6→U5"),
]
raw_sig = []
for gkey, gpretty in GOAL_PRETTY:
    for n in [3, 5]:
        sub = pagf_ep[(pagf_ep.Goal==gkey)&(pagf_ep.N==n)]
        ch = sub[sub.Variant=="Channel_Feature_Gated"].sort_values("Episode_ID")["Accuracy_Pct"].to_numpy()
        sp = sub[sub.Variant=="Spatial_Gated"].sort_values("Episode_ID")["Accuracy_Pct"].to_numpy()
        pg = sub[sub.Variant=="PAGF_Pure"].sort_values("Episode_ID")["Accuracy_Pct"].to_numpy()
        d_sp = sp - ch; _, p_sp = stats.ttest_rel(sp, ch)
        dz_sp = d_sp.mean()/d_sp.std(ddof=1) if d_sp.std(ddof=1)>1e-9 else 0.0
        _, w_sp = stats.wilcoxon(d_sp) if np.any(d_sp != 0) else (0.0, 1.0)
        d_pg = pg - ch; _, p_pg = stats.ttest_rel(pg, ch)
        dz_pg = d_pg.mean()/d_pg.std(ddof=1) if d_pg.std(ddof=1)>1e-9 else 0.0
        _, w_pg = stats.wilcoxon(d_pg) if np.any(d_pg != 0) else (0.0, 1.0)
        raw_sig.append({
            "label": f"{gpretty} ({n}w-10s)",
            "ch": ch.mean(), "sp": sp.mean(), "d_sp": d_sp.mean(), "dz_sp": dz_sp, "p_sp": p_sp, "w_sp": w_sp,
            "pg": pg.mean(), "d_pg": d_pg.mean(), "dz_pg": dz_pg, "p_pg": p_pg, "w_pg": w_pg,
        })

p_sp_holm = holm_bonferroni([r["p_sp"] for r in raw_sig])
p_pg_holm = holm_bonferroni([r["p_pg"] for r in raw_sig])
w_sp_holm = holm_bonferroni([r["w_sp"] for r in raw_sig])
w_pg_holm = holm_bonferroni([r["w_pg"] for r in raw_sig])

sig_rows = []
for i, r in enumerate(raw_sig):
    sp_sig = p_sp_holm[i] < 0.05
    pg_sig = p_pg_holm[i] < 0.05
    sp_tag = "green" if (sp_sig and r["d_sp"] > 0) else ("red" if (sp_sig and r["d_sp"] < 0) else None)
    pg_tag = "red" if (pg_sig and r["d_pg"] < -1.5) else ("green" if (pg_sig and r["d_pg"] > 0.5) else None)
    sp_stat = "Sig (W)" if (sp_sig and w_sp_holm[i] < 0.05) else ("Sig" if sp_sig else "ns")
    pg_stat = "Sig (W)" if (pg_sig and w_pg_holm[i] < 0.05) else ("Sig" if pg_sig else "ns")
    sig_rows.append([
        r["label"], f"{r['ch']:.2f}%",
        (f"{r['sp']:.2f}% ({r['d_sp']:+.2f})", sp_tag), f"{r['dz_sp']:+.2f}", f"{p_sp_holm[i]:.2e} [{sp_stat}]",
        (f"{r['pg']:.2f}% ({r['d_pg']:+.2f})", pg_tag), f"{r['dz_pg']:+.2f}", f"{p_pg_holm[i]:.2e} [{pg_stat}]",
    ])
add_generic_table(
    doc,
    ["Benchmark (K=10)", "Channel Base", "DuoGen-STAG (Δ pp)", "STAG dz", "STAG p_holm", "PAGF_Pure (Δ pp)", "PAGF dz", "PAGF p_holm"],
    sig_rows, col_widths=[2.35, 0.92, 1.55, 0.72, 1.50, 1.55, 0.72, 1.64], font_pt=7.1, center_from=1,
)
add_note(doc, "Two-sided paired t-tests and Wilcoxon signed-rank tests over identical episodes (n=105 on CS/UC, n=150 on Sim), Holm-Bonferroni corrected across m=10 benchmarks. [Sig (W)] = both t-test and Wilcoxon survive p_holm < 0.05; [ns] = non-significant after Holm correction (note DuoGen-STAG's -1.33 pp dip on UC 5w-10s is ns, p_holm=0.073; red = severe PAGF degradation on cross-signer enrollment).", space_before=2, space_after=2)

# Table 4C: Full 360-cell N x K matrix for all 6 variants
add_sec_heading(doc, "Table 4C: Complete 360-Cell Edge Gate Ablation Matrix (6 Matched-Budget Variants, Mean ± Std %)", level=2, page_break=True)
V_ORDER = ["Spatial_Gated", "Channel_Feature_Gated", "Prototype_Only_Gated", "PAGF_Pure", "Scalar_Gated", "PAGF_Calibrated"]
t4c_recs = []
for gi, (glbl, gkey) in enumerate(GOALS_5):
    maps = [to_map(pagf_sm, (pagf_sm.Goal==gkey)&(pagf_sm.Variant==v)) for v in V_ORDER]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, v in enumerate(V_ORDER):
        t4c_recs.append({"band": gi, "left": [glbl if i == 0 else "", v], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["Recognition Goal", "1.50 M Gate Variant"], [1.35, 1.50], t4c_recs, font_pt=6.0)

# =====================================================================
# SECTION 5 — TABLE 5: CROSS-DATASET VALIDATION ON ASL DATASET A (840 CELLS)
# =====================================================================
add_sec_heading(doc, "Section 5 — Table 5.0: Cross-Dataset Validation on ASL Finger Spelling Dataset A (14 Models, 840/840 Cells)")
add_note(doc, "Pugeault & Bowden ASL Dataset A: 65,774 RGB hand images -> 18,000 temporally strided frames (150/signer/class), 5 signers {A–E} × 24 classes, verified 0 MD5 overlap. 3 seeds {42, 100, 2024}.")

ASL_GOALS = [
    ("Unseen Signer (E)",       "cross_signer"),
    ("Unseen Class (14/5/5)",   "unseen_class"),
    ("Simultaneous — Same (E)", "simultaneous_same_e"),
    ("Simultaneous — D→E",      "simultaneous_cross_d_to_e"),
    ("Simultaneous — E→D",      "simultaneous_cross_e_to_d"),
]
piv_asl = asl_df.pivot_table(index="Model", columns="Goal", values="Test_Mean", aggfunc="mean")
piv_asl["Avg60"] = piv_asl.mean(axis=1)
asl_models_sorted = piv_asl.sort_values("Avg60", ascending=False).index.tolist()

# Table 5.0: Overall 60-cell ASL Leaderboard
t5_lb = []
for rank, m in enumerate(asl_models_sorted, 1):
    r_a = piv_asl.loc[m]
    hi = m in ("ViT-B/16", "Conv4+LiteFormer_ChannelGated")
    t5_lb.append([
        str(rank), m,
        f"{r_a['cross_signer']:.2f}%", f"{r_a['unseen_class']:.2f}%",
        f"{r_a['simultaneous_same_e']:.2f}%", f"{r_a['simultaneous_cross_d_to_e']:.2f}%",
        f"{r_a['simultaneous_cross_e_to_d']:.2f}%", (f"{r_a['Avg60']:.2f}%", hi),
    ])
add_generic_table(
    doc,
    ["Rank", "Model (ASL Dataset A)", "Unseen Signer (E)", "Unseen Class (14/5/5)", "Sim Same (E)", "Sim Cross (D→E)", "Sim Cross (E→D)", "60-Cell Overall"],
    t5_lb, col_widths=[0.55, 2.75, 1.30, 1.35, 1.20, 1.25, 1.25, 1.30], font_pt=7.5, center_from=2,
)
add_sec_heading(doc, "Key Cross-Dataset Findings on Hand-Cropped ASL Dataset A", level=2, page_break=False)
add_bullets(doc, [
    ("Edge Tier Generalization (~1.50 M beats 12.4 M ResNet-12): ",
     "Conv4+LiteFormer_ChannelGated (1.50 M, 81.61%) beats 8× larger ResNet-12 (80.91%) and Conv4 (78.60%) overall via translation-invariant channel gating under tight crop shifts (D↔E), while DuoGen-STAG (SpatialGated) ranks #1 scratch model on Unseen Signer (94.26%) and Unseen Class (86.09%)."),
    ("Cross-Language PAGF Failure & Pretrained Branch-Gap Rule: ",
     "PAGF_Pure again collapses on 5w-10s cross-signer enrollment (E→D: 40.28% vs 53.17% ChannelGated, -12.89 pp), independently replicating the ISL failure mode. Among pretrained models, Swin-T (90.63%) / Conv4+Swin-T Score (90.61%) virtually match 3× larger ViT-B/16 (90.73%), while Conv4+ViT-B/16 Gated (89.22%) outperforms Score (88.28%) when Conv4 lags by >12 pp."),
], font_pt=8.2)

# Table 5A: CS + UC (28 rows -> clean 1 page)
add_sec_heading(doc, "Table 5A: ASL Dataset A — Unseen Signer (E) & Unseen Class (14/5/5) Full N × K Matrix (Mean ± Std %)", level=2, page_break=True)
t5a_recs = []
for gi, (glbl, gkey) in enumerate(ASL_GOALS[:2]):
    maps = [to_map(asl_df, (asl_df.Goal==gkey)&(asl_df.Model==m)) for m in asl_models_sorted]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, m in enumerate(asl_models_sorted):
        t5a_recs.append({"band": gi, "left": [glbl if i == 0 else "", m], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["ASL Goal", "Model"], [1.20, 1.95], t5a_recs, font_pt=5.9)

# Table 5B: Sim Same (E) + Sim Cross (D→E) (28 rows -> clean 1 page)
add_sec_heading(doc, "Table 5B: ASL Dataset A — Simultaneous Doubly-Disjoint (Same E & Cross D→E) Full N × K Matrix (Mean ± Std %)", level=2, page_break=True)
t5b_recs = []
for gi, (glbl, gkey) in enumerate(ASL_GOALS[2:4]):
    maps = [to_map(asl_df, (asl_df.Goal==gkey)&(asl_df.Model==m)) for m in asl_models_sorted]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, m in enumerate(asl_models_sorted):
        t5b_recs.append({"band": gi, "left": [glbl if i == 0 else "", m], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["ASL Sim Regime", "Model"], [1.20, 1.95], t5b_recs, font_pt=5.9)

# Table 5C: Sim Cross (E→D) (14 rows -> clean 1 page, zero blank Column 1!)
add_sec_heading(doc, "Table 5C: ASL Dataset A — Simultaneous Doubly-Disjoint (Cross E→D) Full N × K Matrix (Mean ± Std %)", level=2, page_break=True)
t5c_recs = []
for gi, (glbl, gkey) in enumerate(ASL_GOALS[4:]):
    maps = [to_map(asl_df, (asl_df.Goal==gkey)&(asl_df.Model==m)) for m in asl_models_sorted]
    best = {c: max(m[c][0] for m in maps) for c in COLS}
    for i, m in enumerate(asl_models_sorted):
        t5c_recs.append({"band": gi, "left": [glbl if i == 0 else "", m], "cells": [(f"{maps[i][c][0]:.2f}±{maps[i][c][1]:.2f}", maps[i][c][0] == best[c]) for c in COLS]})
add_nk_matrix_table(doc, ["ASL Sim Regime", "Model"], [1.20, 1.95], t5c_recs, font_pt=6.2)

# =====================================================================
# SECTION 6 — TABLE 6: COMPLETE 11-FOLD CROSS-LANGUAGE LOSO
# =====================================================================
add_sec_heading(doc, "Section 6 — Table 6: Complete 11-Fold Cross-Language Leave-One-Signer-Out (LOSO) Validation")
add_note(doc, "100 paired episodes/fold/setting (600 eps/model on ISL, 500 eps/model on ASL). Green bold = Server tier winner (ViT-B/16) and Edge tier winner (DuoGen-STAG).")

loso_models = ["ViT-B/16", "Conv4+ViTB16_Score", "Conv4+LiteFormer_SpatialGated_STAG", "Conv4+LiteFormer_ChannelGated", "Conv4"]

# Table 6A: ISL 6-Fold
add_sec_heading(doc, "Table 6A: 6-Fold MD5-Sanitized LOSO on Mendeley ISL (User_1 – User_6, 5w-10s Per Fold & 6-Fold Means)", level=2, page_break=False)
isl_l = loso_df[loso_df.Dataset == "Mendeley_ISL_6Fold_Sanitized"]
isl_users = ["User_1", "User_2", "User_3", "User_4", "User_5", "User_6"]
t6a_rows = []
for m in loso_models:
    sub = isl_l[isl_l.Model == m]
    per_u = [f"{sub[sub.Test_Signer==u].iloc[0]['Acc_5w10s_Mean']:.2f}%" for u in isl_users]
    m3, s3 = sub["Acc_3w10s_Mean"].mean(), sub["Acc_3w10s_Mean"].std(ddof=1)
    m5, s5 = sub["Acc_5w10s_Mean"].mean(), sub["Acc_5w10s_Mean"].std(ddof=1)
    hi = m in ("ViT-B/16", "Conv4+LiteFormer_SpatialGated_STAG")
    t6a_rows.append([m] + per_u + [(f"{m3:.2f} ± {s3:.2f}%", hi), (f"{m5:.2f} ± {s5:.2f}%", hi)])
add_generic_table(
    doc, ["Model", "User_1", "User_2", "User_3", "User_4", "User_5*", "User_6*", "6-Fold 3w-10s", "6-Fold 5w-10s"],
    t6a_rows, col_widths=[2.55, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 1.65, 1.65], font_pt=7.8, center_from=1,
)
add_note(doc, "* MD5-sanitized folds: all 150 exact MD5-duplicate frames in class 'doctor' shared between User_5 and User_6 were strictly removed from training (zero train/test leakage).", space_before=2, space_after=4)

# Table 6B: ASL 5-Fold
add_sec_heading(doc, "Table 6B: 5-Fold LOSO on ASL Finger Spelling Dataset A (Signers A – E, 5w-10s Per Fold & 5-Fold Means)", level=2, page_break=False)
asl_l = loso_df[loso_df.Dataset == "ASL_Pugeault_5Fold"]
asl_users = ["A", "B", "C", "D", "E"]
t6b_rows = []
for m in loso_models:
    sub = asl_l[asl_l.Model == m]
    per_u = [f"{sub[sub.Test_Signer==u].iloc[0]['Acc_5w10s_Mean']:.2f}%" for u in asl_users]
    m3, s3 = sub["Acc_3w10s_Mean"].mean(), sub["Acc_3w10s_Mean"].std(ddof=1)
    m5, s5 = sub["Acc_5w10s_Mean"].mean(), sub["Acc_5w10s_Mean"].std(ddof=1)
    hi = m in ("ViT-B/16", "Conv4+LiteFormer_SpatialGated_STAG")
    t6b_rows.append([m] + per_u + [(f"{m3:.2f} ± {s3:.2f}%", hi), (f"{m5:.2f} ± {s5:.2f}%", hi)])
add_generic_table(
    doc, ["Model", "Signer A", "Signer B", "Signer C", "Signer D", "Signer E", "5-Fold 3w-10s", "5-Fold 5w-10s"],
    t6b_rows, col_widths=[2.75, 0.95, 0.95, 0.95, 0.95, 0.95, 1.72, 1.73], font_pt=7.8, center_from=1,
)
add_note(doc, "11-Fold Edge Summary (5w-10s): DuoGen-STAG (1.497 M) ranks #1 edge model with lowest cross-signer variance on BOTH datasets — outperforming ChannelGated on 9/11 folds (5/6 ISL, 4/5 ASL; within 0.05–0.09 pp on the other 2) and Conv4 on 10/11 folds (+1.67 pp ISL, +7.28 pp ASL).", space_before=3, space_after=2)

# =====================================================================
# SECTION 7 — EMBEDDED 300-DPI ANALYTICAL FIGURES
# =====================================================================
add_sec_heading(doc, "Section 7 — Figure 1: Cross-Language Accuracy vs. Parameter Pareto Frontier (300 DPI)", level=1, page_break=True)
p_img1 = doc.add_paragraph(); p_img1.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_img1.add_run().add_picture(str(FIG_DIR / "fig_cross_dataset_pareto_isl_asl.png"), width=Inches(10.6))
add_note(doc, "Figure 1: 60-cell mean accuracy vs. parameter count (log scale) across Mendeley ISL (left) and ASL Dataset A (right). DuoGen-STAG / ChannelGated (1.50 M, 236–248 FPS CPU) dominates the low-parameter Pareto knee across both languages.")

add_sec_heading(doc, "Section 7 — Figure 2: DuoGen-STAG 7×7 Spatial Gate Interpretability Heatmaps (300 DPI)", level=1, page_break=True)
p_img2 = doc.add_paragraph(); p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_img2.add_run().add_picture(str(FIG_DIR / "fig_stag_spatial_gate_isl_vs_asl.png"), height=Inches(6.45))
add_note(doc, "Figure 2: Learned 7×7 spatial gate weights G(h,w) on completely unseen signers and unseen signs without any hand-mask supervision. Conv4 local gating focuses directly on fingers/hands (0.76–0.83; ISL Center 0.684 vs Border 0.611; ASL Center 0.736 vs Border 0.576) while routing background/global context to ISLLiteFormer.")

doc.save(DEST_DOCX)
print(f"SUCCESS! Saved Master Analysis DOCX: {DEST_DOCX} ({DEST_DOCX.stat().st_size / 1024:.1f} KB)")
