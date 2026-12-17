"""Make every web address in the exported PDFs clickable (Word writes them as plain text).

    python link_pdfs.py <file.pdf> [...]        # export_docs.ps1 runs this after each PDF export

Adds a link annotation over each visible address: the GitHub repository, the live simulation and every http(s)
address printed in the text (reference URLs included, also when one wraps onto the next line). Local addresses
such as 127.0.0.1 are left as text. Running it twice does not add duplicate links.
"""

from __future__ import annotations

import os
import re
import sys

import pymupdf

FIXED = {
    "github.com/furqanahmadbasra/fyp_edge_ai": "https://github.com/furqanahmadbasra/fyp_edge_ai",
    "furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer":
        "https://furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer/",
}
URL = re.compile(r"https?://[^\s<>\"]+")


def full_urls(page: pymupdf.Page) -> list[str]:
    """http(s) addresses on the page, re-joined when Word wrapped one after a hyphen or slash."""
    text = page.get_text()
    text = re.sub(r"([-/_])\n", r"\1", text)
    out = []
    for u in URL.findall(text):
        u = u.rstrip(".,;:]")
        while u.endswith(")") and u.count(")") > u.count("("):
            u = u[:-1]
        if "127.0.0.1" not in u and "localhost" not in u:
            out.append(u)
    return out


def rects_for(page: pymupdf.Page, shown: str) -> list[pymupdf.Rect]:
    hits = page.search_for(shown)
    if hits:
        return hits
    # wrapped: find the longest prefix on one line and the rest on the next
    for cut in range(len(shown) - 1, 8, -1):
        a, b = shown[:cut], shown[cut:]
        ha, hb = page.search_for(a), page.search_for(b) if len(b) > 2 else []
        if ha and hb:
            return [ha[0], hb[0]]
    return []


def link(path: str) -> int:
    doc = pymupdf.open(path)
    added = 0
    for page in doc:
        have = {(round(l["from"].x0), round(l["from"].y0)) for l in page.get_links() if l.get("uri")}
        targets = {u: u for u in full_urls(page)}
        targets.update({k: v for k, v in FIXED.items()})
        for shown, uri in targets.items():
            for r in rects_for(page, shown):
                if (round(r.x0), round(r.y0)) in have:
                    continue
                page.insert_link({"kind": pymupdf.LINK_URI, "from": r, "uri": uri})
                have.add((round(r.x0), round(r.y0)))
                added += 1
    tmp = path + ".tmp"
    doc.save(tmp, garbage=0, deflate=True)
    doc.close()
    os.replace(tmp, path)
    return added


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{p}: {link(p)} web links added")
