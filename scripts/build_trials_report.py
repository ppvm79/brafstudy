#!/usr/bin/env python3
"""
Generate a clean, de-identified Microsoft Word (.docx) and EPUB3 (.epub) report:
  reports/BRAF_V600E_Texas_Trials_Evaluation_Report.docx
  reports/BRAF_V600E_Texas_Trials_Evaluation_Report.epub

Synthesizes live Dec 2026 Texas/DFW clinical trial eligibility gates with:
  - 13,890-drug lossless BF16 CellGemma-E4B Scout (HT-29)
  - 3-cell-line PIK3CA-WT cross-validation (HT-29, COLO 205, SW1417)
  - Full 4,096-token 5-cell CellGemma-E4B Judge verification
  - Real Tahoe-100M HT-29 lab RNA (including Levothyroxine 4,238-cell dose-response)
  - Real PharmacoDB 6-line BRAF V600E MSS cell killing (170,951 assays)
"""
import html
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
OUT_DOCX = REPORTS_DIR / "BRAF_V600E_Texas_Trials_Evaluation_Report.docx"
OUT_EPUB = REPORTS_DIR / "BRAF_V600E_Texas_Trials_Evaluation_Report.epub"

# Palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x0E, 0x62, 0x77)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x64, 0x74, 0x8B)
RED_WARN = RGBColor(0x99, 0x1B, 0x1B)
GREEN_OK = RGBColor(0x16, 0x65, 0x34)
AMBER_RISK = RGBColor(0x92, 0x40, 0x0E)

HEX_NAVY = "1B365D"
HEX_TEAL = "0E6277"
HEX_ALT_ROW = "F8FAFC"
HEX_WARN_BG = "FEF2F2"
HEX_WARN_BORDER = "DC2626"
HEX_INFO_BG = "EFF6FF"
HEX_INFO_BORDER = "2563EB"
HEX_BORDER = "CBD5E1"


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=75, bottom=75, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=HEX_BORDER):
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    ))


def add_callout(doc, title, lines, fill_hex=HEX_INFO_BG, border_hex=HEX_INFO_BORDER, title_color=NAVY):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.9)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.9)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=100, bottom=100, left=150, right=130)
    cell._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f"</w:tcBorders>"
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    rt = p.add_run(title)
    rt.bold = True
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = title_color
    for i, ln in enumerate(lines):
        pb = cell.add_paragraph()
        pb.paragraph_format.space_before = Pt(1)
        pb.paragraph_format.space_after = Pt(2 if i < len(lines) - 1 else 0)
        pb.paragraph_format.line_spacing = 1.15
        r = pb.add_run(ln)
        r.font.size = Pt(9.4)
        r.font.color.rgb = DARK_TEXT
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_section(doc, num_s, title_s):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(13)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="{HEX_NAVY}"/></w:pBdr>')
    )
    r1 = p.add_run(f"{num_s}  ")
    r1.bold = True
    r1.font.size = Pt(13.5)
    r1.font.color.rgb = TEAL
    r2 = p.add_run(title_s)
    r2.bold = True
    r2.font.size = Pt(13.5)
    r2.font.color.rgb = NAVY


def add_sub(doc, title_s):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title_s)
    r.bold = True
    r.font.size = Pt(11.2)
    r.font.color.rgb = TEAL


def add_body(doc, text, bold_prefix=None, space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(9.8)
        rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = DARK_TEXT


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(9.6)
        rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.font.size = Pt(9.6)
    r.font.color.rgb = DARK_TEXT


def add_table(doc, headers, rows, widths, font_size=8.1, header_bg=HEX_NAVY):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)
    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        c = hdr.cells[j]
        c.width = Inches(widths[j])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(c, header_bg)
        set_cell_margins(c, top=75, bottom=75, left=75, right=75)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = HEX_ALT_ROW if i % 2 == 1 else "FFFFFF"
        for j, v in enumerate(rvals):
            c = row.cells[j]
            c.width = Inches(widths[j])
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(c, bg)
            set_cell_margins(c, top=60, bottom=60, left=75, right=75)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            txt = str(v)
            r = p.add_run(txt)
            r.font.size = Pt(font_size)
            if j == 0:
                r.bold = True
                r.font.color.rgb = NAVY
            elif txt.startswith("KEEP") or txt.startswith("PASS") or txt.startswith("STRONG") or txt.startswith("FAVORABLE"):
                r.bold = True
                r.font.color.rgb = GREEN_OK
            elif txt.startswith("DROP") or txt.startswith("CRITICAL") or txt.startswith("HIGHER"):
                r.bold = True
                r.font.color.rgb = RED_WARN
            elif txt.startswith("DIG") or txt.startswith("HOLD") or txt.startswith("WATCH") or txt.startswith("CONDITIONAL") or txt.startswith("MODERATE") or txt.startswith("COMPARABLE"):
                r.bold = True
                r.font.color.rgb = AMBER_RISK
            else:
                r.font.color.rgb = DARK_TEXT
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(5)
    return tbl


def build_report():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)
        sec.different_first_page_header_footer = True
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("BRAF V600E (MSS) CRC — Texas Clinical Trials & Computational Evaluation Report")
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("De-Identified Clinical-Trial Planning Brief — Review All Options With a GI Medical Oncologist")
        fr.font.size = Pt(8)
        fr.font.color.rgb = MUTED

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.8)
    normal.font.color.rgb = DARK_TEXT

    # Cover Banner
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    banner.columns[0].width = Inches(6.9)
    bc = banner.cell(0, 0)
    bc.width = Inches(6.9)
    set_cell_shading(bc, HEX_NAVY)
    set_cell_margins(bc, top=175, bottom=175, left=190, right=190)
    p1 = bc.paragraphs[0]
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run("BRAF V600E (MSS) COLORECTAL CANCER — TEXAS / DFW & HOUSTON TRIAL EVALUATION")
    r1.bold = True
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    p2 = bc.add_paragraph()
    p2.paragraph_format.space_after = Pt(6)
    r2 = p2.add_run("Clinical Trial Drug Screening, Multi-Line PIK3CA-WT Verification & Post-Encorafenib Sequencing Strategy")
    r2.bold = True
    r2.font.size = Pt(14.5)
    r2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p3 = bc.add_paragraph()
    p3.paragraph_format.space_after = Pt(0)
    r3 = p3.add_run("Prepared: December 13, 2026  |  Molecular Context: BRAF V600E + APC/TP53/SMAD4, MSS, PIK3CA-WT, KRAS-WT (>99.6%; trace 0.1% A59E) | Current SOC: Encorafenib + Panitumumab + 5-FU/LV (Oxaliplatin-allergic, Irinotecan-naïve) | eGFR ~60")
    r3.font.size = Pt(8.8)
    r3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

    add_callout(
        doc,
        "RESEARCH & CLINICAL-DECISION BOUNDARY",
        [
            "This report cross-references live December 13, 2026 ClinicalTrials.gov Texas/DFW/Houston enrollment rules against 52 computational & laboratory drug evaluations (13,890-drug CellGemma-E4B BF16 Scout, 3-cell-line PIK3CA-WT verification across HT-29 / COLO 205 / SW1417, full 4,096-token Judge rollouts, real Tahoe-100M HT-29 RNA, and real 6-line PharmacoDB cell killing).",
            "CellGemma evaluates small-molecule SMILES only; it cannot simulate antibodies, antibody-drug conjugates (ADCs like I-DXd / Temab-A), immune-microenvironment drugs (BOT/BAL, Vizenpistat), or cell therapies. Always make final sequencing, imaging, and trial-enrollment decisions with your GI medical oncology team.",
        ],
        fill_hex=HEX_WARN_BG,
        border_hex=HEX_WARN_BORDER,
        title_color=RED_WARN,
    )

    # ==================== SECTION 1 ====================
    add_section(doc, "SECTION 1", "Executive Trial Ranking & Post-Encorafenib Sequencing Strategy")
    add_body(
        doc,
        "Combining live Texas clinical trial availability (Houston MD Anderson & Dallas/DFW Texas Oncology) with our multi-line computational and wet-lab datasets reveals that trial ORDER matters as much as drug choice. Two specific sequencing traps — (1) starting irinotecan/FOLFIRI before checking Top1-ADC doors like I-DXd, and (2) taking an experimental ERK drug before checking dimer-active RAF trials like S241656 — can permanently close high-value options if triggered prematurely.",
    )

    add_subheading_rows = [
        [
            "STEP 0 (Biomarker Gate)\nRepeat Full ctDNA Panel\n(e.g., Tempus xF+) + PET",
            "Before ANY trial switch",
            "Identifies whether dominant KRAS/NRAS escape (e.g., expansion of trace 0.1% KRAS A59E) or MET amplification occurred.",
            "• Dominant KRAS/NRAS -> Unlocks RMC-6236 (Dallas/Houston) & ERAS-0015 (Houston/Tyler)\n• MET amplification -> Unlocks Temab-A (UTSW Dallas / Houston)",
        ],
        [
            "DOOR 1A (Houston Targeted)\nS241656 (BDTX-4933)\nNCT05786924",
            "MD Anderson Houston &\nSTART San Antonio\n[DIG — Post-BRAFi OK]",
            "Only open US dimer-active RAF blocker explicitly accepting prior approved encorafenib. S241656 + Trametinib scored -13.8 across 3 lines & -0.751 in 4,096-tok Judge (8–9/12 MAPK down in 5/5 cells).",
            "MUST COME BEFORE ULIXERTINIB (bars prior experimental MAPK drugs). Prefer non-irinotecan arm (+ Trametinib) if preserving I-DXd.",
        ],
        [
            "DOOR 1B (Houston Targeted)\nUlixertinib + EC\nNCT05985954",
            "MD Anderson Houston\n[KEEP #2 — Post-BRAF+EGFR]",
            "Cleanest single downstream ERK1/2 escape blocker (covers RAF dimers, RAS & MAP2K1). Killed 6/6 BRAF V600E MSS CRC lines in real PharmacoDB (COLO 205 AAC 0.39, MDST8 0.37).",
            "eGFR ~60 passes CrCl >= 50 cleanly; Grade 2 neuropathy OK; no ILD rule; preserves I-DXd & FOLFIRI for later.",
        ],
        [
            "DOOR 2A (Dallas Local ADC)\nI-DXd (Ifinatamab deruxtecan)\nNCT06330064",
            "Texas Oncology Dallas\n[KEEP #3 — Any Escape]",
            "B7-H3 antibody-drug conjugate delivering Top1 payload (DXd: Apo +3.01, ERBB3 -8.1 on HT-29). Works completely independent of MAPK/RAS/BRAF resistance.",
            "CRITICAL GATE: Bars prior irinotecan / Top1 chemo! Must be evaluated BEFORE starting FOLFIRI. Check ILD/lung criteria.",
        ],
        [
            "DOOR 2B (Dallas / Houston IO)\nVizenpistat + BOT/BAL\nNCT06589440",
            "Texas Oncology Sammons Dallas\n& MD Anderson Houston\n[KEEP #4 — Immune]",
            "Oral ENPP1/STING blocker + next-gen CTLA-4/PD-1 immunotherapy. Flat in tumor-only CellGemma dish as expected (acts via immune microenvironment).",
            "STRONGLY LIVER-DEPENDENT: Highest priority if PET shows NO active liver metastases; lower priority if liver mets are active.",
        ],
        [
            "DOOR 3 (Houston Profiling)\nASCEND-CRC\nNCT07318389",
            "MD Anderson Houston\n[DIG — Biopsy-Matched]",
            "Serial resistance biopsies matched to targeted add-ons on top of standard backbones.",
            "Confirm whether brief oxaliplatin exposure (stopped for allergy) + irinotecan-naïve status qualifies; closes once FOLFIRI starts.",
        ],
        [
            "DOOR 4 (SOC Fallback)\nEncorafenib + Panitumumab\n+ FOLFIRI",
            "Any Oncology Clinic\n[KEEP — Proven SOC]",
            "Strongest proven clinical chemo-swap benchmark (BREAKWATER Cohort 3 PFS 15.2 mo; ECLYPse post-EC mPFS 7.1 mo).",
            "Kidney-safe down to CrCl 30; no neuropathy. Order UGT1A1 genotyping first (encorafenib inhibits UGT1A1). Likely closes I-DXd.",
        ],
    ]
    add_table(
        doc,
        ["Priority Door & Trial ID", "Texas Site & Status", "Biological & Computational Evidence", "Critical Sequencing & Fit Gates (eGFR ~60)"],
        add_subheading_rows,
        [1.5, 1.35, 2.05, 2.0],
        font_size=7.9,
    )

    add_callout(
        doc,
        "WHY POSTPONING IRINOTECAN (~2 WEEKS) UNTIL AFTER PET + MD ANDERSON CONSULT IS STRATEGICALLY SOUND",
        [
            "Because you are currently irinotecan-naïve, staying on your current active regimen (confirmed with your primary oncologist) until Tuesday's PET, pending ctDNA, and your MD Anderson GI consult keeps ALL Top1-sensitive doors open (I-DXd in Dallas, ASCEND-CRC, Temab-A master protocol). Ordering a simple UGT1A1 blood test now ensures zero delay if FOLFIRI is chosen later.",
        ],
        fill_hex=HEX_INFO_BG,
        border_hex=HEX_INFO_BORDER,
        title_color=NAVY,
    )

    # ==================== SECTION 2 ====================
    add_section(doc, "SECTION 2", "Complete Audit of All 59 Small Molecules in the Trial Map (52 Tested)")
    add_body(
        doc,
        "We audited every small-molecule agent listed in the December 13, 2026 88-page Texas trial review: 37 were already evaluated in our 13,890-drug sweep / 4,096-token Judge, and 15 additional publicly disclosed small molecules (plus 19 clinical-trial combinations) were pulled from PubChem and tested head-to-head across HT-29 and your two PIK3CA-WT genetic twins (COLO 205 and SW1417, n=5 cells/line). Five ultra-early proprietary molecules (SW-682, IDE892, HSK42360, REC-7735, JSI-1187) do not yet have public structures in PubChem.",
    )

    add_sub(doc, "2.1 Newly Tested Texas Trial Small Molecules & Combinations (3-Line PIK3CA-WT + 4,096-Tok Judge)")
    t2_headers = ["Drug / Trial Combination", "Texas Trial & Call", "3-Line Mean RankERK (HT29 / C205 / SW14)", "3-Line ERBB3 / BCL-XL / Apo", "4,096-Tok Judge (HT-29 PoolERK)"]
    t2_rows = [
        ["ERAS-0015\n(Pan-RAS(ON) glue)", "HOLD conditional\nNCT06983743 (Houston/Tyler)", "-14.8 (-17.0 / -12.8 / -14.6)", "+10.0 / -5.5 / +0.7", "-0.758 (DUSP6 -1.09, 8–10/12 down; beats RMC solo!)"],
        ["S241656 (BDTX-4933) + Trametinib\n(Open arm in NCT05786924)", "DIG (Post-BRAFi OK)\nNCT05786924 (Houston/SA)", "-13.8 (-11.8 / -16.6 / -12.9)", "+7.6 / -14.0 / -0.2", "-0.751 (SPRY4 -1.59, 8–9/12 MAPK down in 5/5 cells!)"],
        ["S241656 (BDTX-4933) solo\n(Dimer-active RAF)", "DIG (Post-BRAFi OK)\nNCT05786924 (Houston/SA)", "-2.1 (-1.0 / -3.6 / -1.8)\n[CentERK -13.5]", "+1.3 / -8.8 / -0.5", "-0.209 (modest solo like Enco -0.05; needs combo)"],
        ["ODM-212 + RMC-6236\n(Pan-TEAD + Pan-RAS)", "HOLD-low / ASCO 2026\nNCT06725758 (Houston)", "-12.4 (-16.0 / -9.6 / -11.6)", "+10.9 / -5.3 / +0.2", "Echoes ASCO 2026 synergy in 12/23 colon models"],
        ["DXd (I-DXd / Temab-A payload)\n(Top1 cytotoxic payload only)", "KEEP #3 (I-DXd Dallas)\nNCT06330064", "+1.5 (+0.5 / +1.0 / +3.0)", "-8.1 / -4.2 / +1.5 (HT-29 Apo +3.01!)", "MAPK-independent apoptosis (antibody targeting not in CG)"],
        ["ZEN-3694 (BET inhibitor)\n(+ Encorafenib + Cetuximab)", "KEEP-low #5\nNCT06102902 (Houston)", "+2.7 (+0.8 / +8.3 / -1.2)\n[+Enco +4.0]", "-0.6 / -8.1 / -0.3 (HT-29 ERBB3 -8.2)", "-0.167 (non-MAPK transcriptional blocker)"],
        ["Vizenpistat (SR-8541A)\n(ENPP1/STING + BOT/BAL)", "KEEP #4\nNCT06589440 (Dallas/Houston)", "+10.9 (+7.3 / +9.1 / +16.3)", "+9.9 / +1.8 / +1.4", "Expected flat in tumor-only dish (acts on immune T cells)"],
        ["IK-930 / IAG933 / ODM-212 / VT3989\n(YAP/TEAD blockers)", "WATCH / HOLD-low / DROP\n(Houston / Dallas)", "-2.7 / -1.5 / +5.6 / +6.4", "Weak monotherapy ERK across all 3 lines", "Not standalone backups; TEAD needs MAPK partner"],
        ["MRTX1719 (Navlimetostat)\n(MTAP-deleted PRMT5)", "WATCH conditional\nNCT05245500 (DFW TX Onc)", "+0.7 (-0.3 / +2.5 / -0.1)", "-13.0 / -0.6 / -0.3", "Only relevant if surgery tissue confirms MTAP deletion"],
        ["Glumetinib (MET) / WNT974 / Opaganib / Revumenib / CFT1946", "HOLD-distant / WATCH / DROP", "-0.2 / -1.0 / +2.9 / +4.4 / +8.8", "Weak single-agent ERK across 3 lines", "Confirms report WATCH/DROP calls"],
    ]
    add_table(doc, t2_headers, t2_rows, [1.5, 1.3, 1.35, 1.25, 1.5], font_size=7.7, header_bg=HEX_TEAL)

    add_sub(doc, "2.2 Critical Live Dec 2026 Eligibility Corrections (Why Virtual Top Hits Got Dropped)")
    add_body(
        doc,
        "Cross-checking our 13,890-drug computational winners against the live December 13, 2026 ClinicalTrials.gov database caught several decisive enrollment barriers that must be respected in real-world trial planning:",
    )
    add_bullet(doc, "NST-628 (NCT06326411): ", "Scored -0.577 in our Judge (beating Avutometinib -0.191), BUT live Dec 2026 ClinicalTrials.gov shows Part B excludes prior BRAF/MEK inhibitors and NEXT Oncology Dallas is now Active, not recruiting -> DROP for post-encorafenib.")
    add_bullet(doc, "Claturafenib (PF-07799933, NCT05355701): ", "Our #1 unseen single agent (-1.445 Judge), BUT now Active, not recruiting (and CRC required no prior BRAFi) -> DROP until a post-BRAFi successor opens.")
    add_bullet(doc, "RMC-6236 (Daraxonrasib) & ERAS-0015 (Pan-RAS(ON)): ", "Powered all 3 all-time record combos (-1.77 to -1.79 Judge; ERAS-0015 -0.758 solo), BUT trials require a dominant RAS mutation (0.1% KRAS A59E does not qualify) -> HOLD conditional on repeat ctDNA showing dominant KRAS/NRAS escape.")
    add_bullet(doc, "ERAS-007, ASTX029, BGB-3245, DCC-3116, HCQ+EC (NCT05576896): ", "Completed or terminated -> Ulixertinib (NCT05985954) remains the sole open US ERK1/2 trial for BRAF V600E CRC.")
    add_bullet(doc, "Eliglustat (Cerdelga) & Plixorafenib (FORTE): ", "Both confirmed DROP — Eliglustat scored flat (-1.9) on HT-29 with a 500–1,000x human PK gap and Braftovi CYP3A4 wipeout; Plixorafenib scored weak (-2.1) and had only 8% solo ORR in AACR 2026 CRC data.")
    add_bullet(doc, "Note on Mosperafenib, Fimepinostat & Gedatolisib (13,890-Drug Stars): ", "While these three led our global 13,890-drug screen (Judge -1.31 / -1.30 / -1.19; Fimepinostat COLO 205 AAC 0.87, Gedatolisib 0.59), none currently has a dedicated open Texas post-encorafenib BRAF V600E CRC arm — worth asking MD Anderson if any Phase 1/2 basket expansion is opening in 2027.")

    # ==================== SECTION 3 ====================
    add_section(doc, "SECTION 3", "Deep Dive on Active Texas Doors: Fit, Safety & Risk vs. SOC")
    t3_headers = ["Active Texas Trial", "Mechanism & Sites", "Key Side Effects & Monitoring", "Kidney / Organ Fit (eGFR ~60)", "Risk vs. Current SOC"]
    t3_rows = [
        [
            "NCT05985954\nUlixertinib + EC\n(KEEP #2)",
            "ERK1/2i + Encorafenib + Cetuximab\nMD Anderson (Houston)",
            "Acneiform/maculopapular rash (76–79%, ~19% G3), diarrhea (44–48%), nausea, fatigue; retinal vein occlusion / CSR eye check.",
            "PASS: CrCl >= 50 or Cr <= 1.5x ULN. QTc <= 480. Grade 2 neuropathy OK. No ILD rule.",
            "MODERATE-HIGHER (Skin/Eye)\nHigher rash + eye check than SOC; well-matched to MAPK escape.",
        ],
        [
            "NCT05786924\nS241656 (BDTX-4933)\n± EGFR/chemo or Trametinib\n(DIG)",
            "Dimer-active RAF blocker\nMD Anderson (Houston) &\nSTART (San Antonio)",
            "MAPK-class rash, diarrhea, fatigue, LFTs; adding Trametinib adds CPK, eye (CSR), and echo (LVEF) monitoring.",
            "PASS: No strict kidney/nerve/lung exclusion in public text; excludes retinal vein occlusion & known MEK1/2 mut.",
            "MODERATE (Early-Phase)\nNovel Phase 1/2 dimer blocker; take BEFORE Ulixertinib.",
        ],
        [
            "NCT06330064\nI-DXd (Ifinatamab deruxtecan)\n(KEEP #3)",
            "B7-H3 Top1-payload ADC\nTexas Oncology P.A. (Dallas)",
            "Nausea, fatigue, anemia/neutropenia (Top1 chemo payload), interstitial lung disease (ILD) / pneumonitis risk.",
            "CHECK: Bars prior irinotecan/Top1 drugs & ILD/pneumonitis history. Confirm exact CrCl protocol rule.",
            "COMPARABLE-HIGHER (Lung/Marrow)\nRequires strict ILD vigilance; must precede FOLFIRI.",
        ],
        [
            "NCT06589440\nVizenpistat + BOT/BAL\n(KEEP #4)",
            "ENPP1/STING + anti-CTLA-4/PD-1\nTexas Oncology Sammons (Dallas)\n& MD Anderson (Houston)",
            "Immune-related AEs: colitis/diarrhea (especially CTLA-4), hepatitis, thyroiditis/endocrinopathies, rash, fatigue.",
            "CHECK: Liver metastasis status strongly affects response; monitor kidney/thyroid autoimmune flares closely with IgAN.",
            "HIGHER (Autoimmune/Colitis)\nDifferent organ risks (colitis/hepatitis/nephritis); best if no liver mets.",
        ],
        [
            "NCT06102902\nZEN-3694 + EC\n(KEEP-low #5)",
            "BET epigenetic blocker + EC\nMD Anderson (Houston)",
            "Thrombocytopenia (BET class), fatigue, nausea, diarrhea, dysgeusia + EC rash.",
            "PASS kidney (CrCl >= 50), BUT requires neuropathy <= Grade 1, no PPIs, 2+ wk encorafenib washout; confirm prior panitumumab rule.",
            "COMPARABLE-HIGHER (Platelets)\nMore restrictive washout/neuropathy rules than Ulixertinib.",
        ],
        [
            "Conditional DFW/Houston:\nTemab-A (NCT07196644) /\nRMC-6236 (NCT06445062) /\nERAS-0015 (NCT06983743)",
            "c-MET ADC (UTSW Dallas) /\nPan-RAS(ON) (NEXT Dallas &\nMD Anderson Houston)",
            "Temab-A: Top1 ADC cytopenias, edema, ILD.\nRMC-6236 / ERAS-0015: High-rate rash (86–88%), mucositis (40–55%), diarrhea.",
            "CONDITIONAL: Temab-A unlocks ONLY on MET amp (no prior-Top1 rule!). RMC-6236/ERAS-0015 unlock ONLY on dominant RAS escape.",
            "COMPARABLE-HIGHER (Skin/ILD)\nTop-tier biological match IF repeat ctDNA triggers them.",
        ],
    ]
    add_table(doc, t3_headers, t3_rows, [1.3, 1.3, 1.65, 1.45, 1.2], font_size=7.7)

    # ==================== SECTION 4 ====================
    add_section(doc, "SECTION 4", "Supportive Medications, Levothyroxine Lab Audit & Organ Safety")

    add_sub(doc, "4.1 Does Levothyroxine (Thyroid Hormone) Speed Up BRAF V600E Colon Cancer?")
    add_body(
        doc,
        "Because preclinical studies have suggested high-dose T4 can bind integrin alpha-v/beta-3, we directly audited real wet-lab Tahoe-100M HT-29 RNA responses to L-Thyroxine across 4,238 real BRAF V600E cells (Plates 4, 5, and 6) alongside our 13,890-drug CellGemma screen and clinical epidemiology:",
    )
    levo_headers = ["Levothyroxine Concentration (Tahoe-100M HT-29)", "Multiple vs. Normal Human Free T4 (~15 pM)", "Real HT-29 Mean ERK", "Core Proliferation (MYC / CCND1 / MKI67)", "Statistically Significant Nudges (padj < 0.05)"]
    levo_rows = [
        ["0.05 uM (Plate 4, n=1,318 cells)", "~3,000x human free T4", "-0.023 (FLAT)", "MYC -0.90, CCND1 -0.60, MKI67 -0.10", "Mild BCL2L1 +0.45, VEGFA +0.21, EREG +0.35"],
        ["0.50 uM (Plate 5, n=815 cells)", "~33,000x human free T4", "-0.036 (FLAT)", "MYC -0.40, CCND1 -0.26, MKI67 -0.19", "Mild DUSP6 +0.46, AREG +0.37, VEGFA +0.29, BCL2L1 +0.26"],
        ["5.00 uM (Plate 6, n=2,105 cells)", "~330,000x human free T4", "-0.060 (FLAT)", "MYC -0.53, CCND1 -0.05, MKI67 +0.14", "Mild HBEGF +0.59, EREG +0.58, AREG +0.56, DUSP6 +0.52, VEGFA +0.43"],
        ["CellGemma 13,890-Drug Scout (HT-29)", "5.0 uM in-silico", "RankERK -2.01 (T3: -4.05)", "ERBB3 -8.16, MYC -17.8 (no spike)", "Zero pro-growth MAPK acceleration"],
    ]
    add_table(doc, levo_headers, levo_rows, [1.55, 1.25, 1.0, 1.45, 1.65], font_size=7.8, header_bg=HEX_TEAL)

    add_bullet(doc, "Clinical Bottom Line on Levothyroxine: ", "Standard replacement-dose levothyroxine does NOT accelerate BRAF V600E CRC growth in real HT-29 cells or large human cohort studies. Do NOT stop or under-dose prescribed levothyroxine — untreated hypothyroidism directly lowers eGFR (risking kidney decline and trial CrCl >= 50 eligibility). Simply aim to keep TSH comfortably inside the normal euthyroid range (avoid over-replacement / suppressed TSH), and check TSH + Free T4 periodically.")
    add_bullet(doc, "Encorafenib (Braftovi) Strong CYP3A4 Induction (2026 Label): ", "Encorafenib strongly induces CYP3A4 at steady state (reducing midazolam exposure by 82%). Levothyroxine and duloxetine are NOT major CYP3A4 substrates (safe), whereas CYP3A4-cleared add-ons (including eliglustat, certain IgAN/cardiac drugs, and some trial agents) can be wiped out — always review every medication with an oncology pharmacist.")
    add_bullet(doc, "CRITICAL 5-FU / Irinotecan Safety Notes: ", "(1) NEVER take brivudine anywhere near 5-FU (irreversible DPYD inhibition -> fatal toxicity). (2) Request UGT1A1 genotyping before ever adding irinotecan/FOLFIRI because encorafenib inhibits UGT1A1. (3) Avoid unsupervised high-dose IV vitamin C or NSAIDs with reduced kidney reserve (eGFR ~60).")

    # ==================== SECTION 5 ====================
    add_section(doc, "SECTION 5", "MD Anderson Consultation Prep Checklist (PET + Pending ctDNA)")
    add_sub(doc, "5.1 Records to Upload / Bring Before the Consultation")
    add_bullet(doc, "Imaging: ", "Latest PET scan actual DICOM images (CD or electronic push) + written radiology report.")
    add_bullet(doc, "Liquid Biopsies: ", "Baseline full Tempus xF+ 523-gene panel AND the newly drawn ctDNA result (confirm whether it is a full gene panel or MRD-only tracker).")
    add_bullet(doc, "Surgical Pathology & Tissue Biomarkers: ", "Pathology report from surgery 4 months ago; confirm whether tissue DNA+RNA NGS, MET copy number, HER2 IHC, and MTAP IHC were run (and ensure tissue blocks/slides can be requested if needed).")
    add_bullet(doc, "Treatment & Kidney Baseline: ", "Exact dates of Encorafenib + Panitumumab + 5-FU/LV, exact date/details of the oxaliplatin allergic reaction (confirming irinotecan-naïve status), plus recent CMP/eGFR (~60) and urine protein/creatinine.")

    add_sub(doc, "5.2 Decision Branches Based on PET & New ctDNA")
    add_bullet(doc, "Scenario A — PET Clear (No Measurable Disease): ", "If ctDNA cleared/dropped, stay on your winning regimen. If ctDNA stays positive without visible spots, confirm full-panel vs MRD, verify surgery tissue MET/HER2/MTAP, and keep your MD Anderson chart active for rapid future access.")
    add_bullet(doc, "Scenario B — PET Shows Measurable Progression: ", "(1) If isolated/limited spots -> ask about local resection/ablation/histotripsy + fresh tissue biopsy. (2) Run/review full progression ctDNA for dominant KRAS/NRAS (-> RMC-6236 / ERAS-0015) or MET amp (-> Temab-A UTSW Dallas / Houston). (3) If no dominant RAS/MET -> ask MD Anderson specifically about sequencing S241656 (NCT05786924) vs Ulixertinib + EC (NCT05985954) vs ASCEND-CRC (NCT07318389), AND protect your I-DXd (NCT06330064 Dallas) Top1 slot before ever starting FOLFIRI/irinotecan. (4) If PET shows no active liver mets, also weigh Vizenpistat + BOT/BAL (NCT06589440). (5) Ask whether the selected protocol uses eGFR or Cockcroft-Gault CrCl.")

    doc.save(OUT_DOCX)
    print(f"Successfully wrote {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")
    export_docx_to_epub(doc, OUT_EPUB)


def iter_block_items(parent):
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in parent.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def para_to_xhtml(p):
    txt = p.text.strip()
    if not txt:
        return ""
    parts = []
    for run in p.runs:
        if not run.text:
            continue
        esc = html.escape(run.text)
        parts.append(f"<strong>{esc}</strong>" if run.bold else esc)
    inner = "".join(parts) if parts else html.escape(txt)
    if p.style and p.style.name == "List Bullet":
        return f'<li class="bullet">{inner}</li>'
    if p.runs and p.runs[0].bold and p.runs[0].font.size and p.runs[0].font.size.pt >= 11.0:
        return f"<h1>{html.escape(txt)}</h1>" if txt.startswith("SECTION ") else f"<h2>{html.escape(txt)}</h2>"
    return f"<p>{inner}</p>"


def table_to_xhtml(tbl):
    if len(tbl.rows) == 1 and len(tbl.columns) == 1:
        cell = tbl.cell(0, 0)
        shd = cell._tc.xpath(".//w:shd/@w:fill")
        fill = shd[0] if shd else ""
        cls = "banner" if fill == HEX_NAVY else ("warn-box" if fill == HEX_WARN_BG else "info-box")
        inner = []
        for idx, cp in enumerate(cell.paragraphs):
            t = cp.text.strip()
            if not t:
                continue
            esc = html.escape(t)
            inner.append(f'<p class="box-title"><strong>{esc}</strong></p>' if idx == 0 else f"<p>{esc}</p>")
        return f'<div class="{cls}">\n' + "\n".join(inner) + "\n</div>"

    rows_html = []
    for r_idx, row in enumerate(tbl.rows):
        cells_html = []
        tag = "th" if r_idx == 0 else "td"
        for c_idx, cell in enumerate(row.cells):
            lines = [html.escape(cp.text.strip()) for cp in cell.paragraphs if cp.text.strip()]
            content = "<br/>".join(lines)
            cls = ""
            raw = cell.text.strip()
            if r_idx > 0:
                if c_idx == 0:
                    cls = ' class="col-key"'
                elif raw.startswith(("DROP", "CRITICAL", "HIGHER")):
                    cls = ' class="risk-high"'
                elif raw.startswith(("KEEP", "PASS", "STRONG", "FAVORABLE")):
                    cls = ' class="risk-low"'
                elif raw.startswith(("DIG", "HOLD", "WATCH", "CONDITIONAL", "MODERATE", "COMPARABLE")):
                    cls = ' class="risk-med"'
            cells_html.append(f"<{tag}{cls}>{content}</{tag}>")
        rows_html.append("<tr>" + "".join(cells_html) + "</tr>")
    return f'<div class="tbl-wrap"><table>\n<thead>{rows_html[0]}</thead>\n<tbody>\n' + "\n".join(rows_html[1:]) + "\n</tbody>\n</table></div>"


def export_docx_to_epub(doc, out_epub):
    chapters = []
    cur_title = "Overview & Research Boundary"
    cur_blocks = []

    def flush():
        if not cur_blocks:
            return
        merged, in_ul = [], False
        for blk in cur_blocks:
            if blk.startswith('<li class="bullet">'):
                if not in_ul:
                    merged.append("<ul>")
                    in_ul = True
                merged.append(blk)
            else:
                if in_ul:
                    merged.append("</ul>")
                    in_ul = False
                merged.append(blk)
        if in_ul:
            merged.append("</ul>")
        chapters.append((cur_title, "\n".join(merged)))

    for item in iter_block_items(doc):
        if isinstance(item, docx.text.paragraph.Paragraph):
            txt = item.text.strip()
            if txt.startswith("SECTION "):
                flush()
                cur_title = txt.replace("  ", ": ")
                cur_blocks = [f"<h1>{html.escape(cur_title)}</h1>"]
            else:
                h = para_to_xhtml(item)
                if h:
                    cur_blocks.append(h)
        else:
            cur_blocks.append(table_to_xhtml(item))
    flush()

    book_id = f"urn:uuid:{uuid.uuid4()}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    book_title = "BRAF V600E (MSS) CRC — Texas Clinical Trials & Computational Evaluation Report"
    css = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Georgia, serif; color: #1f2937; line-height: 1.5; margin: 1em; font-size: 0.96em; }
h1 { color: #1b365d; font-size: 1.45em; border-bottom: 2px solid #1b365d; padding-bottom: 0.25em; margin-top: 1.2em; }
h2 { color: #0e6277; font-size: 1.15em; margin-top: 1.1em; margin-bottom: 0.4em; }
p { margin: 0.45em 0; }
ul { margin: 0.4em 0 0.7em 1.2em; padding: 0; }
li { margin: 0.3em 0; }
.banner { background-color: #1b365d; color: #ffffff; padding: 1em 1.2em; border-radius: 6px; margin-bottom: 1em; }
.banner .box-title { color: #93c5fd; font-size: 0.9em; letter-spacing: 0.04em; margin-bottom: 0.3em; }
.banner p { color: #f8fafc; }
.warn-box { background-color: #fef2f2; border-left: 4px solid #dc2626; padding: 0.8em 1em; margin: 0.9em 0; border-radius: 3px; }
.warn-box .box-title { color: #991b1b; }
.info-box { background-color: #eff6ff; border-left: 4px solid #2563eb; padding: 0.8em 1em; margin: 0.9em 0; border-radius: 3px; }
.info-box .box-title { color: #1b365d; }
.tbl-wrap { overflow-x: auto; margin: 0.8em 0; }
table { width: 100%; border-collapse: collapse; font-size: 0.82em; }
th { background-color: #1b365d; color: #ffffff; text-align: left; padding: 6px 7px; border: 1px solid #cbd5e1; }
td { padding: 6px 7px; border: 1px solid #cbd5e1; vertical-align: top; }
tr:nth-child(even) td { background-color: #f8fafc; }
.col-key { font-weight: bold; color: #1b365d; }
.risk-high { font-weight: bold; color: #991b1b; }
.risk-med { font-weight: bold; color: #92400e; }
.risk-low { font-weight: bold; color: #166534; }
""".strip()

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""

    chap_files = []
    for i, (title, body_html) in enumerate(chapters, 1):
        fname = f"chap{i:02d}.xhtml"
        xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">
<head><meta charset="UTF-8"/><title>{html.escape(title)}</title><link rel="stylesheet" type="text/css" href="styles.css"/></head>
<body>\n{body_html}\n</body>
</html>"""
        etree.fromstring(xhtml.encode("utf-8"))
        chap_files.append((f"chap{i:02d}", fname, title, xhtml))

    nav_items = "\n".join(f'      <li><a href="{fn}">{html.escape(ti)}</a></li>' for _, fn, ti, _ in chap_files)
    nav_xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">
<head><meta charset="UTF-8"/><title>Table of Contents</title><link rel="stylesheet" type="text/css" href="styles.css"/></head>
<body><nav epub:type="toc" id="toc"><h1>Table of Contents</h1><ol>\n{nav_items}\n</ol></nav></body>
</html>"""
    etree.fromstring(nav_xhtml.encode("utf-8"))

    ncx_points = "\n".join(
        f'    <navPoint id="navPoint-{idx}" playOrder="{idx}"><navLabel><text>{html.escape(ti)}</text></navLabel><content src="{fn}"/></navPoint>'
        for idx, (_, fn, ti, _) in enumerate(chap_files, 1)
    )
    toc_ncx = f"""<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="{book_id}"/><meta name="dtb:depth" content="1"/><meta name="dtb:totalPageCount" content="0"/><meta name="dtb:maxPageNumber" content="0"/></head>
  <docTitle><text>{html.escape(book_title)}</text></docTitle>
  <navMap>\n{ncx_points}\n  </navMap>
</ncx>"""
    etree.fromstring(toc_ncx.encode("utf-8"))

    manifest_items = "\n".join(f'    <item id="{cid}" href="{fn}" media-type="application/xhtml+xml"/>' for cid, fn, _, _ in chap_files)
    spine_items = "\n".join(f'    <itemref idref="{cid}"/>' for cid, _, _, _ in chap_files)
    content_opf = f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="BookId" xml:lang="en">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="BookId">{book_id}</dc:identifier>
    <dc:title>{html.escape(book_title)}</dc:title>
    <dc:language>en</dc:language>
    <dc:creator>BRAF V600E Computational &amp; Clinical Trial Synthesis</dc:creator>
    <meta property="dcterms:modified">{modified}</meta>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="css" href="styles.css" media-type="text/css"/>
{manifest_items}
  </manifest>
  <spine toc="ncx">\n{spine_items}\n  </spine>
</package>"""
    etree.fromstring(content_opf.encode("utf-8"))

    with zipfile.ZipFile(out_epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/styles.css", css, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", content_opf, compress_type=zipfile.ZIP_DEFLATED)
        for _, fn, _, xhtml in chap_files:
            zf.writestr(f"OEBPS/{fn}", xhtml, compress_type=zipfile.ZIP_DEFLATED)

    print(f"Successfully wrote {out_epub} ({out_epub.stat().st_size:,} bytes, {len(chap_files)} chapters, XML verified)")


if __name__ == "__main__":
    build_report()
