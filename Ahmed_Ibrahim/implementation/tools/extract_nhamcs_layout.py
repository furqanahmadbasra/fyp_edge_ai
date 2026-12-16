"""Reads the column positions of the fields we use from each year's official NHAMCS ED codebook (PDF) and
writes them to ternary_diagnostic/data/nhamcs_layout.json. Run once after downloading the codebooks:

    python tools/extract_nhamcs_layout.py <folder with docYY ED PDFs>

Requires PyMuPDF (only for this tool, not for training)."""

import json
import re
import sys
from pathlib import Path

import pymupdf

FIELDS = ["AGE", "SEX", "TEMPF", "PULSE", "RESPR", "BPSYS", "POPCT",
          *[f"RFV{i}" for i in range(1, 6)], *[f"DIAG{i}" for i in range(1, 6)],
          *[f"PRDIAG{i}" for i in range(1, 6)], "HOSPCODE", "PATCODE"]
# "-+" because the codebooks contain typos such as "130--133" for DIAG3.
ENTRY = re.compile(r"(\d+) (\d+) (\d+)(?:\s?-+\s?(\d+))? \[([A-Z0-9]+)\]")
OUT = Path(__file__).resolve().parents[1] / "ternary_diagnostic" / "data" / "nhamcs_layout.json"


def year_of(pdf: Path) -> int:
    m = re.search(r"doc(\d{2})", pdf.name)
    return 2000 + int(m.group(1))


def layout(pdf: Path) -> dict:
    text = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pymupdf.open(pdf)))
    found = {}
    for item, length, start, end, name in ENTRY.findall(text):
        if name in FIELDS and name not in found:
            start, length = int(start), int(length)
            end = int(end) if end else start
            if end - start + 1 != length:
                raise ValueError(f"{pdf.name}: {name} length {length} does not match {start}-{end}")
            found[name] = [start, end]
    missing = sorted(set(FIELDS) - set(found))
    return {"fields": found, "missing": missing}


def main(folder: str) -> None:
    result = {}
    for pdf in sorted(Path(folder).glob("doc*.pdf")):
        year = year_of(pdf)
        result[str(year)] = layout(pdf)
        print(year, "fields:", len(result[str(year)]["fields"]), "missing:", result[str(year)]["missing"])
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written:", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
