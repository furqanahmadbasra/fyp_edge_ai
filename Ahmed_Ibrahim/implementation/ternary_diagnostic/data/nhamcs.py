"""NHAMCS emergency-department public-use files (US CDC/NCHS): an open source of triage records.

Each year is one fixed-width text file inside edYYYY.zip; column positions come from that year's
official codebook (see tools/extract_nhamcs_layout.py and nhamcs_layout.json). Every record holds triage
vital signs, up to five coded reasons for visit (RFV) and up to five ICD-10-CM diagnoses, so the cohort has
the same columns as the MIMIC-IV-ED cohort and uses the same label ontology.

Patients cannot be linked across visits in NHAMCS, so records are grouped by emergency department and year
for splitting, which is stricter than a visit-level split.

Use is limited to statistical analysis; no attempt may be made to identify individuals or hospitals
(see the NHAMCS readme).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from .ontology import icd10_label, visit_label

LAYOUT_FILE = Path(__file__).with_name("nhamcs_layout.json")
# ICD-10-CM diagnoses start in 2016. The reason-for-visit list was read from the 2018-2022 codebooks. The
# 2016-2017 codebooks only link to the 2015 list, which is no longer online, so the meaning of each code in
# those years was checked from the data instead (scratch/verify_rfv_2016_17.py): every mapped complaint
# except "confusion" (23 visits) carries its matching diagnosis family as often as in 2018-2022.
YEARS = tuple(range(2016, 2023))
UNVERIFIED_RFV = {2016: frozenset({"5842.0"}), 2017: frozenset({"5842.0"})}  # confusion: too few visits to confirm

# Reason-for-visit codes (2022 codebook, Appendix II) -> complaint tokens. NHAMCS stores them x10 (14400).
RFV_TOKENS = {
    "1440.0": "cough",
    "1415.0": "shortness_of_breath",   # shortness of breath
    "1420.0": "shortness_of_breath",   # labored or difficult breathing (dyspnea)
    "1010.0": "fever",
    "1005.0": "fever",                 # chills (as in the text synonyms)
    "1050.0": "chest_pain",
    "1050.1": "chest_pain",
    "1425.0": "wheeze",
    "1470.0": "sputum",                # abnormalities of sputum or phlegm
    "1470.2": "sputum",                # pus in sputum
    "1470.3": "sputum",                # excessive sputum
    "1470.1": "haemoptysis",           # coughing up blood
    "1455.0": "sore_throat",           # symptoms referable to throat
    "1455.1": "sore_throat",           # soreness
    "1455.2": "sore_throat",           # pain
    "1455.4": "sore_throat",           # irritation
    "5842.0": "confusion",             # altered level of consciousness
}
# Reasons that name a disease (the 2000-2999 module) or an infection are never used as input, for the
# same reason diagnosis words are removed from MIMIC complaints.
DIAGNOSIS_LIKE_RFV = {"1445.0", "1450.0", "1450.1", "1455.3"}
RESPIRATORY_TOKENS = frozenset({"cough", "shortness_of_breath", "wheeze", "sputum", "haemoptysis", "sore_throat"})


def load_layouts(path: Path = LAYOUT_FILE) -> dict[int, dict[str, list[int]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(year): entry["fields"] for year, entry in data.items()}


def rfv_code(raw) -> str | None:
    """'14400' -> '1440.0'; blanks (-9) and other negative codes -> None."""
    try:
        value = int(str(raw).strip())
    except ValueError:
        return None
    return f"{value // 10}.{value % 10}" if value > 0 else None


def is_disease_rfv(code: str) -> bool:
    return 2000.0 <= float(code) < 3000.0 or code in DIAGNOSIS_LIKE_RFV


def complaints_from_rfv(codes: list[str | None], ignore: frozenset[str] = frozenset()
                        ) -> tuple[tuple[str, ...], bool]:
    """Coded reasons -> (complaint tokens, whether some other symptom was also given).

    Codes in `ignore` are skipped entirely (neither a token nor "other"), for codes whose meaning is not
    confirmed in that survey year."""
    tokens, other = [], False
    for code in codes:
        if code is None or code in ignore or is_disease_rfv(code):
            continue
        token = RFV_TOKENS.get(code)
        if token is None:
            other = True
        elif token not in tokens:
            tokens.append(token)
    return tuple(tokens), other


def icd10_code(raw) -> str | None:
    """'J189' or 'J18-' (masked fourth digit) -> 'J189' / 'J18'; blanks (-9) -> None."""
    text = str(raw).strip().replace("-", "")
    return text if text and text[0].isalpha() else None


def _number(raw, scale: float = 1.0, invalid: tuple[int, ...] = ()) -> float | None:
    try:
        value = int(str(raw).strip())
    except ValueError:
        return None
    if value < 0 or value in invalid:
        return None
    return value / scale


def read_year(zip_path: str | Path, layout: dict[str, list[int]]):
    """One year's fixed-width file -> DataFrame of the fields in `layout` (as strings)."""
    import pandas as pd

    with zipfile.ZipFile(zip_path) as archive:
        member = max(archive.infolist(), key=lambda m: m.file_size)  # the data file
        raw = archive.read(member).decode("latin-1")
    names = list(layout)
    colspecs = [(layout[n][0] - 1, layout[n][1]) for n in names]  # codebook positions are 1-based
    return pd.read_fwf(io.StringIO(raw), colspecs=colspecs, names=names, dtype=str, header=None)


def find_zip(root: Path, year: int) -> Path | None:
    for path in sorted(root.glob("*.zip")):
        if path.stem.lower() == f"ed{year}":
            return path
    return None


def build_nhamcs_cohort(root: str | Path, years: tuple[int, ...] = YEARS, min_age: int = 18):
    """Adult visits with a respiratory complaint or a definite respiratory ICD-10 diagnosis."""
    import pandas as pd

    root = Path(root)
    layouts = load_layouts()
    rows = []
    for year in years:
        path = find_zip(root, year)
        if path is None:
            continue
        frame = read_year(path, layouts[year])
        for rec in frame.itertuples(index=False):
            age = _number(rec.AGE)
            if age is None or age < min_age:
                continue
            codes = []
            for k in range(1, 6):
                code = icd10_code(getattr(rec, f"DIAG{k}"))
                probable = getattr(rec, f"PRDIAG{k}", None)
                if code and str(probable).strip() != "1":  # skip probable / rule-out diagnoses
                    codes.append((code, 10))
            tokens, other = complaints_from_rfv([rfv_code(getattr(rec, f"RFV{k}")) for k in range(1, 6)],
                                                UNVERIFIED_RFV.get(year, frozenset()))
            respiratory_code = any(icd10_label(c) is not None for c, _ in codes)
            if not (set(tokens) & RESPIRATORY_TOKENS) and not respiratory_code:
                continue
            sex = {"1": "F", "2": "M"}.get(str(rec.SEX).strip())
            rows.append({
                "subject_id": len(rows) + 1,
                "stay_id": int(f"{year}{int(rec.HOSPCODE):04d}{int(rec.PATCODE):04d}"),
                "age": age,
                "sex": sex,
                "resp_rate": _number(rec.RESPR),
                "spo2": _number(rec.POPCT),
                "temperature": _number(rec.TEMPF, scale=10.0),       # implied decimal, Fahrenheit
                "heart_rate": _number(rec.PULSE, invalid=(998,)),     # 998 = Doppler
                "sbp": _number(rec.BPSYS, invalid=(998,)),
                "chief_complaint": "other symptom" if other else "",
                "complaints": ";".join(tokens),
                "label": visit_label(codes),
                "icd_codes": ";".join(f"{c}:10" for c, _ in codes),
                "patient_id": f"nhamcs_{year}_ed{int(rec.HOSPCODE)}",  # grouping unit for splits
                "source": "nhamcs",
                "year": year,
            })
    return pd.DataFrame(rows)
