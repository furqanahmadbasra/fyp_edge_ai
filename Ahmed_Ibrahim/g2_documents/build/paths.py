"""Where the builders write the finished Mid Defense files: one folder at the repository root, `Mid_Defense/`.

    Mid_Defense/1_Documents     SRS, SDS, Test Plan, Baseline/MVS report, Literature-to-Design study (DOCX + PDF)
    Mid_Defense/2_Presentation  the deck (HTML, PDF, PPTX) and its media (simulation film)
    Mid_Defense/3_Deep_Dives    one pipeline deep dive per member (DOCX + PDF)
    Mid_Defense/4_Supporting    preparation notes, rubric playbook, defense Q&A log, datasets note

Sources (builders, spec.py, figures, evidence) stay in Ahmed_Ibrahim/g2_documents.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MID = REPO / "Mid_Defense"
DOCS = MID / "1_Documents"
PRESENTATION = MID / "2_Presentation"
DEEP_DIVES = MID / "3_Deep_Dives"
SUPPORTING = MID / "4_Supporting"

for _d in (DOCS, PRESENTATION, DEEP_DIVES, SUPPORTING):
    _d.mkdir(parents=True, exist_ok=True)
