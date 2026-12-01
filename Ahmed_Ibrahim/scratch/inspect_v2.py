import docx
import sys
sys.stdout.reconfigure(encoding='utf-8')

doc = docx.Document('fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Proposal_Final_v2.docx')
print('Num paragraphs:', len(doc.paragraphs))
print('Num tables:', len(doc.tables))

print('\n--- HEADINGS ---')
for p in doc.paragraphs:
    txt = p.text.strip()
    if p.style.name.startswith('Heading') or (txt.isupper() and len(txt) < 80 and len(txt) > 3):
        print(f"[{p.style.name}] {txt}")

print('\n--- TABLES SUMMARY ---')
for idx, tbl in enumerate(doc.tables):
    rows = len(tbl.rows)
    cols = len(tbl.columns)
    first_row = [c.text.strip().replace('\n', ' ') for c in tbl.rows[0].cells]
    header_str = " | ".join(first_row)[:120]
    print(f"Table {idx+1} ({rows}x{cols}): {header_str}")
