import re
import zipfile
import pymupdf
import docx

BASE = "../../fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Proposal_Final_v2"
d = pymupdf.open(BASE + ".pdf")
text = "\n".join(p.get_text() for p in d)

literal = {
    "placeholder 'Right-click'": "Right-click",
    "Word field error": "Error!",
    "unresolved citation '[@'": "[@",
    "stray markup '_{'": "_{",
    "stray markup '^{'": "^{",
    "stray asterisk": "*",
    "em dash": "—",
    "double space": "  ",
}
for name, pat in literal.items():
    print(f"{name:32s}: {text.count(pat)}")

ai_words = ["delve", "leverag", "seamless", "cutting-edge", "robust", "furthermore", "moreover", "crucial",
            "pivotal", "groundbreaking", "revolution", "game-chang", "unlock", "harness", "empower",
            "landscape", "realm", "tapestry", "in conclusion", "it is worth noting", "bulletproof",
            "world's first", "world’s first", "unprecedented", "showcase", "underscore", "notably",
            "paradigm shift", "state-of-the-art", "additionally", "in summary"]
low = text.lower()
hits = {w: low.count(w) for w in ai_words if low.count(w)}
print("AI-style words found:", hits if hits else "none")

dd = docx.Document(BASE + ".docx")
cp = dd.core_properties
print("metadata -> author:", cp.author, "| last_modified_by:", cp.last_modified_by,
      "| comments:", repr(cp.comments), "| title:", cp.title)

z = zipfile.ZipFile(BASE + ".docx")
body = z.read("word/document.xml").decode("utf8")
styles = z.read("word/styles.xml").decode("utf8")
print("colours in body:", set(re.findall(r'w:color w:val="([0-9A-Fa-f]{6}|auto)"', body)))
print("colours in styles:", set(re.findall(r'w:color w:val="([0-9A-Fa-f]{6}|auto)"', styles)))
print("cell fills:", set(re.findall(r'w:fill="([0-9A-Fa-f]{6}|auto)"', body)))
print("themeColor refs in body:", body.count("w:themeColor"))
fonts = set(re.findall(r'w:ascii="([^"]+)"', body + styles))
print("fonts referenced:", fonts)
app = z.read("docProps/app.xml").decode("utf8")
print("application:", re.findall(r"<Application>(.*?)</Application>", app))
print("pages:", len(d))
