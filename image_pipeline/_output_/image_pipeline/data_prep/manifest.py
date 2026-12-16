"""Build one manifest table (one row per image) across all image datasets.

Columns: path, dataset, group_id, source_label, label, split
group_id identifies a patient, so no patient can appear in two splits.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import KERMANY_FOLDER_MAP, TBX11K_FOLDER_MAP, chestxray14_class

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
MANIFEST_COLUMNS = ["path", "dataset", "group_id", "source_label", "label"]


def chestxray14_manifest(csv_path, image_dir, conflict_policy: str = "drop") -> pd.DataFrame:
    """ChestX-ray14: image_dir must hold all extracted PNGs in one folder."""
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        label = chestxray14_class(r["Finding Labels"], conflict_policy)
        if label is None:
            continue
        rows.append({
            "path": os.path.join(str(image_dir), r["Image Index"]),
            "dataset": "chestxray14",
            "group_id": str(r["Patient ID"]),
            "source_label": r["Finding Labels"],
            "label": label,
        })
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


_KERMANY_PNEUMONIA_ID = re.compile(r"^(person\d+)", re.IGNORECASE)
_KERMANY_NORMAL_ID = re.compile(r"^(?:normal\d*-)?im-(\d+)", re.IGNORECASE)


def kermany_patient_id(filename: str) -> str:
    """Patient id from a Kermany file name, so one patient never spans two splits.

    PNEUMONIA files: person1_bacteria_1.jpeg      -> person1
    NORMAL files:    IM-0115-0001.jpeg            -> im0115
                     NORMAL2-IM-0381-0001.jpeg    -> im0381
    Anything else falls back to the file stem (one image = one patient).
    """
    m = _KERMANY_PNEUMONIA_ID.match(filename)
    if m:
        return m.group(1).lower()
    m = _KERMANY_NORMAL_ID.match(filename)
    if m:
        return "im" + m.group(1)
    return Path(filename).stem


def kermany_manifest(root) -> pd.DataFrame:
    """Kermany chest X-ray set (NORMAL / PNEUMONIA folders).

    Only folders under a path containing 'chest' are used. Any path containing 'OCT'
    is skipped, because the Kermany OCT (retina) set also has a NORMAL folder.
    """
    rows = []
    for folder in Path(root).rglob("*"):
        if not folder.is_dir() or folder.name not in KERMANY_FOLDER_MAP or "__MACOSX" in folder.parts:
            continue
        parts_lower = [p.lower() for p in folder.parts]
        if any("oct" in p for p in parts_lower) or not any("chest" in p for p in parts_lower):
            continue
        label = KERMANY_FOLDER_MAP[folder.name]
        for img in folder.iterdir():
            if img.suffix.lower() not in IMAGE_EXTS or img.name.startswith("._"):
                continue
            rows.append({
                "path": str(img),
                "dataset": "kermany",
                "group_id": kermany_patient_id(img.name),
                "source_label": folder.name,
                "label": label,
            })
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def tbx11k_manifest(root) -> pd.DataFrame:
    """TBX11K: each image is one patient, so the image path is its own group."""
    rows = []
    for folder in Path(root).iterdir():
        if not folder.is_dir():
            continue
        key = folder.name.lower()
        if key not in TBX11K_FOLDER_MAP:
            continue
        label = TBX11K_FOLDER_MAP[key]
        for img in folder.rglob("*"):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                rows.append({
                    "path": str(img),
                    "dataset": "tbx11k",
                    "group_id": str(img),
                    "source_label": folder.name,
                    "label": label,
                })
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def assign_patient_splits(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Patient-level, label-stratified split: fold 0 -> test, fold 1 -> val, rest -> train."""
    from sklearn.model_selection import StratifiedGroupKFold

    groups = (df["dataset"] + ":" + df["group_id"].astype(str)).to_numpy()
    y = df["label"].to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                 .split(np.zeros(len(df)), y, groups))

    split = np.full(len(df), "train", dtype=object)
    split[folds[1][1]] = "val"
    split[folds[0][1]] = "test"

    out = df.copy()
    out["split"] = split

    per_patient = out.assign(_g=groups).groupby("_g")["split"].nunique()
    if (per_patient > 1).any():
        raise RuntimeError("Patient leakage across splits detected.")
    return out
