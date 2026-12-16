import docx
import sys
sys.stdout.reconfigure(encoding='utf-8')

doc = docx.Document('fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Proposal_Final_v2.docx')

# Print Table 1, 2, 3
for t_idx in [0, 1, 2]:
    tbl = doc.tables[t_idx]
    print(f"\n=================== TABLE {t_idx+1} ===================")
    for row in tbl.rows:
        row_txt = [c.text.strip().replace('\n', ' ') for c in row.cells]
        print(" | ".join(row_txt))

# Extract Section 3 Literature Review and Section 5.2 Modality Encoders
print("\n=================== SECTION 3 LITERATURE REVIEW & 5.2 ===================")
capture = False
for p in doc.paragraphs:
    txt = p.text.strip()
    if '3. LITERATURE REVIEW' in txt or '3.1 Modality-Specific' in txt:
        capture = True
    if '4. PROJECT OVERVIEW' in txt:
        capture = False
    if '5.2 Modality Encoders' in txt:
        capture = True
    if '5.3 Multimodal Integration' in txt:
        capture = False
    if capture and txt:
        print(f"[{p.style.name}] {txt}")
