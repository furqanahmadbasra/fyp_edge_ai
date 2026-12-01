import re
import docx
from pptx import Presentation

DRAFTS = "../../fyp1/05_proposal_drafts/"

slides = []
for i, s in enumerate(Presentation(DRAFTS + "Ternary_Diagnostic_FYP1_Defense_Presentation.pptx").slides, 1):
    parts = []
    for sh in s.shapes:
        if sh.has_text_frame:
            parts.append(sh.text_frame.text)
        if getattr(sh, "has_table", False) and sh.has_table:
            parts += [c.text for r in sh.table.rows for c in r.cells]
    if s.has_notes_slide:
        parts.append(s.notes_slide.notes_text_frame.text)
    slides.append((f"Slide {i}", " ".join(parts)))

sd = docx.Document(DRAFTS + "Ternary_Diagnostic_FYP1_Presentation_Script.docx")
script_text = " ".join([p.text for p in sd.paragraphs] +
                       [c.text for t in sd.tables for r in t.rows for c in r.cells])
report = docx.Document(DRAFTS + "Ternary_Diagnostic_FYP1_Proposal_Final.docx")
report_text = " ".join([p.text for p in report.paragraphs] +
                       [c.text for t in report.tables for r in t.rows for c in r.cells])

# (label, regex for the stale/unsupported claim, what the final report says)
CHECKS = [
    ("TIMCI 42% -> 84% sensitivity", r"42\s*%|84\s*%", "removed: TIMCI is a protocol with no results"),
    ("sub-15 ms latency", r"15\s*ms|15 milliseconds|15ms", "target is under 500 ms on a CPU-only laptop"),
    ("2.7 GB VRAM budget", r"2[.,]7\s*GB|2,72\d|2\.8 GB|VRAM", "removed; deployment is CPU-only"),
    ("<1.8 ms text latency", r"1\.8\s*m", "removed; only the system-level 500 ms target"),
    ("2.56M text parameters", r"2\.56", "3.16 million parameters"),
    ("2.14 MB total size", r"2\.14|2\.5 MB", "about 3.5 MB (3.51 MB)"),
    ("600x size reduction", r"600\s*(x|×|times|-fold)", "more than ten times smaller than FP32"),
    ("71x energy as our result", r"71\s*(x|×|times)", "71.4-fold is BitNet's own estimate, cited as such"),
    ("6-layer vision transformer", r"6-layer (Vision|ViT)|6-layer architecture where|compact 6-layer V", "8 blocks, 192-D, 3 heads"),
    ("ViT tokens of dimension 256", r"tokens of dimension 256|visual tokens of dimension 256", "patch dimension 192, projected to 256"),
    ("ClinicalBERT 89.1% / student 87.8% results", r"89\.1|87\.8|91\.8", "removed: no published source"),
    ("L2-cache / 99.9% memory claims", r"L2 cache|99\.9|0% memory", "removed"),
    ("'first' / world-first claims", r"\bfirst\b.*(framework|to unite|ternary multimodal|1\.58-bit tri)", "'to our knowledge' only"),
    ("60,000 child deaths in Pakistan", r"60,000", "WHO global: 740,180 children (2019)"),
    ("64% rural / 1 per 150k / 5,000+ BHUs", r"64\s*%|150,?000|150k|5,000\+", "61% rural; more than 5,400 BHUs"),
    ("8.5 million COPD adults", r"8\.5 million", "removed: unsourced"),
    ("SDG 12 & 13 Green AI", r"SDG 12|SDG 13|12 & 13|12 and 13", "report maps SDG 3, 9 and 10 only"),
    ("GPU laptop as deployment target", r"4GB VRAM|4 ?GB (laptop )?GPU|laptop GPU", "CPU-only laptop; GPU for training only"),
]
REQUIRED = [
    ("Advisor name", r"Khuram Shahzad"),
    ("Co-Advisor name", r"Imran Ali"),
    ("3.5 MB total size", r"3\.5\d? MB"),
    ("under 500 ms CPU target", r"500 ms"),
    ("8-block ViT", r"8 blocks|8-block|eight"),
    ("Registration numbers", r"46023|46297|46450"),
]


def scan(name, text):
    hits = []
    for label, pat, fix in CHECKS:
        m = re.findall(pat, text, flags=re.I)
        if m:
            hits.append((label, fix))
    return hits


print("=== STALE OR UNSUPPORTED CLAIMS STILL PRESENT ===")
for name, text in slides:
    for label, fix in scan(name, text):
        print(f"  {name:9s} | {label:40s} -> report: {fix}")
for label, fix in scan("Script", script_text):
    print(f"  {'Script':9s} | {label:40s} -> report: {fix}")

print("\n=== SAME CHECKS ON THE FINAL REPORT (should be empty) ===")
bad = scan("Report", report_text)
print("  none" if not bad else "\n".join(f"  {l}" for l, _ in bad))

print("\n=== FACTS FROM THE REPORT MISSING IN DECK / SCRIPT ===")
deck_all = " ".join(t for _, t in slides)
for label, pat in REQUIRED:
    d = bool(re.search(pat, deck_all, re.I))
    s = bool(re.search(pat, script_text, re.I))
    print(f"  {label:28s} deck: {'yes' if d else 'MISSING':8s} script: {'yes' if s else 'MISSING'}")

print("\n=== WHAT THE SCRIPT SAYS ABOUT SLIDES ===")
print("  script slide headings:", len(re.findall(r"SLIDE \d+", script_text)), "| deck slides:", len(slides))
