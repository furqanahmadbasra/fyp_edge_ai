"""Structural checks of the generated LaTeX file (no TeX installation needed)."""

import re
import sys
from collections import Counter

path = sys.argv[1]
t = open(path, encoding="utf-8").read()
print("lines:", t.count("\n"), "| non-ASCII characters:", sorted({c for c in t if ord(c) > 127}) or "none")

depth = bad = 0
for ch in re.sub(r"\\[{}]", "", t):
    depth += ch == "{"
    depth -= ch == "}"
    bad += depth < 0
print("brace balance:", depth, "| negative-depth events:", bad)

begins = Counter(re.findall(r"\\begin\{(\w+\*?)\}", t))
ends = Counter(re.findall(r"\\end\{(\w+\*?)\}", t))
print("unmatched \\begin:", dict(begins - ends) or "none", "| unmatched \\end:", dict(ends - begins) or "none")

cite_groups = re.findall(r"\\cite\{([^}]*)\}", t)
order = []
for grp in cite_groups:
    for k in grp.split(","):
        if k not in order:
            order.append(k)
items = re.findall(r"\\bibitem\{([^}]*)\}", t)
print("cited keys:", len(order), "| bibitems:", len(items), "| cited but missing:", set(order) - set(items) or "none",
      "| never cited:", set(items) - set(order) or "none")
print("first-citation order equals bibliography order (numbers match Word):", order == items)
print("tables:", t.count("\\begin{table}"), "| figures:", t.count("\\begin{figure}"),
      "| equations:", t.count("\\begin{equation}"), "| callout boxes:", t.count("\\begin{calloutbox}"))
print("sections:", len(re.findall(r"\\section\*", t)), "| subsections:", len(re.findall(r"\\subsection\*", t)))
for pkg in re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", t):
    pass
print("packages:", ", ".join(re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", t)))
