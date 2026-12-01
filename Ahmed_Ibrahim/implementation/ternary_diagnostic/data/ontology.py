"""Common label ontology (Table 7 of the design document): every source label -> one of four classes.

0 normal, 1 pneumonia, 2 COPD, 3 other respiratory. `None` means the sample is excluded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

NORMAL, PNEUMONIA, COPD, OTHER = 0, 1, 2, 3

# ----- audio -----

ICBHI_DIAGNOSES = {
    "healthy": NORMAL,
    "pneumonia": PNEUMONIA,
    "lrti": PNEUMONIA,
    "copd": COPD,
    "urti": OTHER,
    "bronchiectasis": OTHER,
    "bronchiolitis": OTHER,
    "asthma": OTHER,
}


def icbhi_label(diagnosis: str) -> int | None:
    return ICBHI_DIAGNOSES.get(diagnosis.strip().lower())


_KAUH_OTHER = ("asthma", "bron", "pleural", "plueral", "effusion", "fibrosis")


def kauh_label(diagnosis: str) -> int | None:
    """KAUH diagnoses, including combined ones such as 'Asthma and lung fibrosis'.

    Heart failure is not a respiratory diagnosis, so every recording that mentions it is excluded.
    """
    d = diagnosis.strip().lower()
    if not d or "heart" in d:
        return None
    if "pneumonia" in d:
        return PNEUMONIA
    if "copd" in d:
        return COPD
    if any(key in d for key in _KAUH_OTHER):
        return OTHER
    if d in {"n", "normal", "healthy"}:
        return NORMAL
    return None


# ----- radiographs -----

CXR14_PRIORITY = (
    (PNEUMONIA, {"Pneumonia", "Consolidation"}),
    (COPD, {"Emphysema"}),
    (OTHER, {"Effusion", "Infiltration", "Atelectasis", "Fibrosis"}),
)


def chestxray14_label(finding_labels: str) -> int | None:
    """'Finding Labels' of ChestX-ray14 ('A|B|C'). Multi-label images take the highest-priority class;
    images whose findings are all outside the ontology (e.g. only Cardiomegaly) are excluded."""
    findings = {f.strip() for f in finding_labels.split("|") if f.strip()}
    if findings == {"No Finding"}:
        return NORMAL
    for label, names in CXR14_PRIORITY:
        if findings & names:
            return label
    return None


def kermany_label(class_folder: str) -> int | None:
    name = class_folder.strip().upper()
    if name == "NORMAL":
        return NORMAL
    if name in {"PNEUMONIA", "BACTERIA", "VIRUS"}:
        return PNEUMONIA
    return None


# ----- clinical codes -----

def _normalize_code(code: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(code).upper())


def icd10_label(code: str) -> int | None:
    c = _normalize_code(code)
    if not c.startswith("J") or len(c) < 3 or not c[1:3].isdigit():
        return None
    block = int(c[1:3])
    if 12 <= block <= 18 or block == 22:
        return PNEUMONIA
    if block in (43, 44):
        return COPD
    return OTHER


def icd9_label(code: str) -> int | None:
    c = _normalize_code(code)
    if len(c) < 3 or not c[:3].isdigit():
        return None  # V and E codes are never respiratory diagnoses
    block = int(c[:3])
    if 480 <= block <= 486 or c.startswith("4870"):
        return PNEUMONIA
    if block in (491, 492, 496):
        return COPD
    if 460 <= block <= 519:
        return OTHER
    return None


def icd_label(code: str, version: int) -> int | None:
    return icd10_label(code) if int(version) == 10 else icd9_label(code)


LABEL_PRIORITY = (PNEUMONIA, COPD, OTHER)


def visit_label(codes: Iterable[tuple[str, int]]) -> int:
    """A visit with a respiratory complaint: the highest-priority respiratory code, or normal if none."""
    labels = {icd_label(code, version) for code, version in codes}
    for label in LABEL_PRIORITY:
        if label in labels:
            return label
    return NORMAL


def has_respiratory_code(codes: Iterable[tuple[str, int]]) -> bool:
    return any(icd_label(code, version) is not None for code, version in codes)
