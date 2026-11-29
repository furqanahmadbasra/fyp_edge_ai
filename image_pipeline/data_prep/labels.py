"""Dataset-to-class mappings. Not part of inference.

Class ids come from common.py: 0 Healthy, 1 COPD, 2 Pneumonia, 3 Others.
"""
from __future__ import annotations

from common import COPD, HEALTHY, OTHERS, PNEUMONIA

CONFLICT_POLICIES = ("drop", "copd", "pneumonia")

# TBX11K folder name (lower-case) -> class. Confirm the folder names after download.
TBX11K_FOLDER_MAP = {
    "healthy": HEALTHY,
    "sick": OTHERS,   # sick but non-TB
    "tb": OTHERS,     # tuberculosis: decision pending with supervisor
}

KERMANY_FOLDER_MAP = {
    "NORMAL": HEALTHY,
    "PNEUMONIA": PNEUMONIA,
}


def chestxray14_class(finding_labels: str, conflict_policy: str = "drop") -> int | None:
    """Map a ChestX-ray14 'Finding Labels' string such as 'Emphysema|Nodule' to a class id.

    Returns None when the image should be excluded.
    """
    if conflict_policy not in CONFLICT_POLICIES:
        raise ValueError(f"conflict_policy must be one of {CONFLICT_POLICIES}")

    labels = {part.strip() for part in str(finding_labels).split("|") if part.strip()}
    if not labels:
        return None

    has_emphysema = "Emphysema" in labels
    has_pneumonia = "Pneumonia" in labels

    if has_emphysema and has_pneumonia:
        if conflict_policy == "drop":
            return None
        return COPD if conflict_policy == "copd" else PNEUMONIA
    if has_emphysema:
        return COPD
    if has_pneumonia:
        return PNEUMONIA
    if labels == {"No Finding"}:
        return HEALTHY
    return OTHERS  # any other radiographic finding
