import docx
import sys
sys.stdout.reconfigure(encoding='utf-8')

doc = docx.Document('fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Proposal_Final_v2.docx')
full_text = '\n'.join([p.text for p in doc.paragraphs])
for t in doc.tables:
    for row in t.rows:
        full_text += '\n' + ' '.join([c.text for c in row.cells])

queries = [
    'MFITN', 'E2Net', 'NMF', 'BiGRU', 'EBiLSTM', 'ASBO', 
    'tandfonline', 's41598', '3967058', 'Cochleogram',
    'Taylor & Francis', 'Scientific Reports'
]

for q in queries:
    found = q.lower() in full_text.lower()
    print(f'Query "{q}": {found}')
