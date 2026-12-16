import urllib.request, json, urllib.parse, sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

queries = [
    'ALMANACH febrile illness Keitel',
    'Integrated Management of Childhood Illness WHO guidelines Lancet',
    'ClinicalBERT Alsentzer'
]

headers = {'User-Agent': 'FYPResearch/1.0 (mailto:your-email@example.com)'}

for q in queries:
    url = f'https://api.crossref.org/works?query={urllib.parse.quote(q)}&rows=2'
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            items = json.loads(r.read().decode('utf-8'))['message']['items']
            print(f'=== QUERY: {q} ===')
            for it in items:
                print("  Title:", it.get('title', [''])[0])
                print("  Venue:", it.get('container-title', [''])[0])
                print("  DOI: https://doi.org/" + it.get('DOI', ''))
                print("  Year:", it.get('issued', {}).get('date-parts', [['']])[0][0])
                print()
    except Exception as e:
        print(f"ERR {q}: {e}")
