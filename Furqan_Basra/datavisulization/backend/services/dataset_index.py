from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import DATA_SET_ROOT, DATASET_CONFIGS, classify_clinical_group


@dataclass(frozen=True)
class RawAudioEntry:
    dataset_id: str
    index: int
    filename: str
    rel_path: str
    abs_path: Path
    patient_id: str
    diagnosis: str
    clinical_class: str
    device_or_mode: str
    chest_location: str
    extra_meta: dict[str, Any]


_INDEX_CACHE: dict[str, list[RawAudioEntry]] = {}


def _load_icbhi_diagnoses(root: Path) -> dict[str, str]:
    diag_path = root / "patient_diagnosis.csv"
    mapping: dict[str, str] = {}
    if not diag_path.exists():
        return mapping
    with diag_path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                mapping[row[0].strip()] = row[1].strip()
    return mapping


def _load_bracets_metadata(root: Path) -> dict[str, dict[str, str]]:
    meta_path = root / "Metadata" / "Metadata.txt"
    mapping: dict[str, dict[str, str]] = {}
    if not meta_path.exists():
        return mapping
    with meta_path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            sid = (row.get("SubjectID") or "").strip()
            if sid:
                mapping[sid] = {
                    "diagnosis": (row.get("Diagnosis") or "Unknown").strip(),
                    "age": (row.get("Age") or "").strip(),
                    "gender": (row.get("Gender") or "").strip(),
                    "place": (row.get("Place") or "").strip(),
                }
    return mapping


def parse_icbhi_cycles(txt_path: Path) -> list[dict[str, Any]]:
    if not txt_path.exists():
        return []
    cycles: list[dict[str, Any]] = []
    with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                try:
                    cycles.append(
                        {
                            "start": float(parts[0]),
                            "end": float(parts[1]),
                            "crackle": int(parts[2]),
                            "wheeze": int(parts[3]),
                        }
                    )
                except ValueError:
                    continue
    return cycles


def _scan_icbhi() -> list[RawAudioEntry]:
    root = DATASET_CONFIGS["icbhi"]["root"]
    audio_dir = root / "audio_and_txt_files"
    if not audio_dir.exists():
        return []
    diag_map = _load_icbhi_diagnoses(root)
    entries: list[RawAudioEntry] = []
    for idx, wav_path in enumerate(sorted(audio_dir.glob("*.wav"))):
        parts = wav_path.stem.split("_")
        patient_id = parts[0] if len(parts) >= 1 else "Unknown"
        chest_loc = parts[2] if len(parts) >= 3 else "—"
        acq_mode = parts[3] if len(parts) >= 4 else "—"
        equipment = parts[4] if len(parts) >= 5 else "—"
        diagnosis = diag_map.get(patient_id, "Unknown")
        entries.append(
            RawAudioEntry(
                dataset_id="icbhi",
                index=idx,
                filename=wav_path.name,
                rel_path=str(wav_path.relative_to(DATA_SET_ROOT)),
                abs_path=wav_path,
                patient_id=f"ICBHI_{patient_id}",
                diagnosis=diagnosis,
                clinical_class=classify_clinical_group("icbhi", diagnosis),
                device_or_mode=f"{equipment} ({acq_mode})",
                chest_location=chest_loc,
                extra_meta={"txt_path": str(wav_path.with_suffix(".txt"))},
            )
        )
    return entries


def _scan_kauh() -> list[RawAudioEntry]:
    root = DATASET_CONFIGS["kauh"]["root"]
    audio_dir = root / "Audio Files"
    if not audio_dir.exists():
        return []
    entries: list[RawAudioEntry] = []
    for idx, wav_path in enumerate(sorted(audio_dir.glob("*.wav"))):
        head, _, tail = wav_path.stem.partition("_")
        mode_prefix = "".join(ch for ch in head if ch.isalpha()) or "—"
        patient_num = "".join(ch for ch in head if ch.isdigit()) or head
        fields = [p.strip() for p in tail.split(",")] if tail else []
        diagnosis = fields[0] if len(fields) >= 1 and fields[0] else "Unknown"
        if diagnosis.upper() == "N":
            diagnosis = "Normal"
        sound_type = fields[1] if len(fields) >= 2 and fields[1] else "—"
        chest_loc = fields[2] if len(fields) >= 3 and fields[2] else "—"
        age = fields[3] if len(fields) >= 4 and fields[3] else "—"
        gender = fields[4] if len(fields) >= 5 and fields[4] else "—"
        entries.append(
            RawAudioEntry(
                dataset_id="kauh",
                index=idx,
                filename=wav_path.name,
                rel_path=str(wav_path.relative_to(DATA_SET_ROOT)),
                abs_path=wav_path,
                patient_id=f"KAUH_{patient_num}",
                diagnosis=diagnosis,
                clinical_class=classify_clinical_group("kauh", diagnosis),
                device_or_mode=f"Littmann 3200 ({mode_prefix})",
                chest_location=chest_loc,
                extra_meta={"sound_type": sound_type, "age": age, "gender": gender},
            )
        )
    return entries


def _scan_bracets() -> list[RawAudioEntry]:
    root = DATASET_CONFIGS["bracets"]["root"]
    data_dir = root / "Data"
    if not data_dir.exists():
        return []
    meta_map = _load_bracets_metadata(root)
    entries: list[RawAudioEntry] = []
    for idx, wav_path in enumerate(sorted(data_dir.rglob("*.wav"))):
        rel_parts = wav_path.relative_to(data_dir).parts
        subject_id = rel_parts[0] if len(rel_parts) >= 1 else "Unknown"
        mode = rel_parts[2] if len(rel_parts) >= 3 else "—"
        stem_parts = wav_path.stem.split("_")
        chest_loc = stem_parts[2] if len(stem_parts) >= 3 else "—"
        meta = meta_map.get(subject_id, {})
        diagnosis = meta.get("diagnosis", "Unknown")
        entries.append(
            RawAudioEntry(
                dataset_id="bracets",
                index=idx,
                filename=wav_path.name,
                rel_path=str(wav_path.relative_to(DATA_SET_ROOT)),
                abs_path=wav_path,
                patient_id=f"BRACETS_{subject_id}",
                diagnosis=diagnosis,
                clinical_class=classify_clinical_group("bracets", diagnosis),
                device_or_mode=f"Littmann 3200 ({mode})",
                chest_location=chest_loc,
                extra_meta={
                    "age": meta.get("age", "—"),
                    "gender": meta.get("gender", "—"),
                    "place": meta.get("place", "—"),
                },
            )
        )
    return entries


def get_dataset_entries(dataset_id: str) -> list[RawAudioEntry]:
    if dataset_id not in DATASET_CONFIGS:
        raise KeyError(f"Unknown dataset: {dataset_id}")
    if dataset_id not in _INDEX_CACHE:
        scanners = {
            "icbhi": _scan_icbhi,
            "kauh": _scan_kauh,
            "bracets": _scan_bracets,
        }
        _INDEX_CACHE[dataset_id] = scanners[dataset_id]()
    return _INDEX_CACHE[dataset_id]


def get_dataset_class_counts(entries: list[RawAudioEntry]) -> dict[str, int]:
    counts = {"all": len(entries), "normal": 0, "copd": 0, "pneumonia": 0, "other": 0}
    for e in entries:
        counts[e.clinical_class] = counts.get(e.clinical_class, 0) + 1
    return counts


def list_datasets_summary() -> list[dict[str, Any]]:
    summaries = []
    for ds_id, cfg in DATASET_CONFIGS.items():
        entries = get_dataset_entries(ds_id)
        summaries.append(
            {
                "id": ds_id,
                "name": cfg["name"],
                "subtitle": cfg["subtitle"],
                "total_files": len(entries),
                "class_counts": get_dataset_class_counts(entries),
            }
        )
    return summaries
