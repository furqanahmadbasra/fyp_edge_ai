"""Checks that the links in the exported PDF exist and land on the right pages."""

import re
import sys
from collections import Counter

import pymupdf

doc = pymupdf.open(sys.argv[1])
kinds = Counter()
problems = []
checked = Counter()
for pno, page in enumerate(doc):
    for link in page.get_links():
        text = " ".join(page.get_textbox(link["from"]).split())
        if link["kind"] == pymupdf.LINK_URI:
            kinds["external (URL, DOI, arXiv)"] += 1
            continue
        target = link.get("page", -1)
        target_text = doc[target].get_text() if target >= 0 else ""
        cite = re.search(r"\[(\d+)\]", text)
        xref = re.search(r"(Table|Figure|Equation|Section) (\d+(?:\.\d+)?)", text)
        if pno < 4:
            kinds["contents / lists"] += 1
        elif cite:
            kinds["citation"] += 1
            # a link box can also cover a citation on the next line, so any of the numbers may be the link
            numbers = re.findall(r"\[(\d+)\]", text)
            if not any(re.search(rf"^\[{n}\]", target_text, re.M) for n in numbers):
                problems.append(f"page {pno + 1}: citation {numbers} -> page {target + 1}")
            checked["citation"] += 1
        elif xref:
            kinds["cross-reference"] += 1
            kind, num = xref.groups()
            want = {"Table": f"Table {num}:", "Figure": f"Figure {num}:", "Equation": f"({num})",
                    "Section": f"{num} " if "." in num else f"{num}. "}[kind]
            if want not in target_text:
                problems.append(f"page {pno + 1}: {kind} {num} -> page {target + 1} (expected '{want}')")
            checked["cross-reference"] += 1
        else:
            kinds["other internal"] += 1
            problems.append(f"page {pno + 1}: unrecognised internal link '{text}'")
print("links by type:", dict(kinds))
print("targets verified:", dict(checked))
print("PDF outline entries:", len(doc.get_toc()))
print("problems:", problems or "none")
