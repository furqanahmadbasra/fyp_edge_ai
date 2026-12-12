from __future__ import annotations

from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APP_ROOT.parent
DATA_SET_ROOT = WORKSPACE_ROOT / "project_fyp" / "data_set"
PROCESSED_COMBINED_DIR = WORKSPACE_ROOT / "project_fyp" / "audio_pipeline" / "data_processed_combined_4khz"
PROCESSED_METADATA_CSV = PROCESSED_COMBINED_DIR / "metadata.csv"
STATIC_DIR = APP_ROOT / "static"

PROCESSED_LABEL_NAMES = {
    0: "Healthy",
    1: "COPD",
    2: "Pneumonia",
    3: "Other",
}

VALID_CLASS_FILTERS = {"all", "normal", "copd", "pneumonia", "other"}

DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "icbhi": {
        "id": "icbhi",
        "name": "ICBHI 2017",
        "subtitle": "Portugal & Greece · 4 Stethoscopes",
        "root": DATA_SET_ROOT / "archive" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database",
    },
    "kauh": {
        "id": "kauh",
        "name": "KAUH",
        "subtitle": "Jordan · King Abdullah Univ. Hospital",
        "root": DATA_SET_ROOT / "anotherdataset_kauh",
    },
    "bracets": {
        "id": "bracets",
        "name": "BRACETS",
        "subtitle": "Portugal · TbDb + TbCS Auscultations",
        "root": DATA_SET_ROOT / "BRACETS",
    },
}


def classify_clinical_group(dataset_id: str, raw_diagnosis: str) -> str:
    """Map hospital-specific diagnosis strings into FYP 3-class + Other groups."""
    d = (raw_diagnosis or "").strip().lower()
    if d in {"healthy", "normal", "n"}:
        return "normal"
    if d == "copd":
        return "copd"
    if d == "pneumonia" or (dataset_id == "bracets" and d == "infection"):
        return "pneumonia"
    return "other"
