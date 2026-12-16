"""MIMIC-IV-ED triage cohort: extraction from the raw tables and the tokenised dataset."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..constants import CLASS_NAMES
from ..models.text.tokenizer import (
    NUMERIC_FIELDS,
    ClinicalTokenizer,
    TriageRecord,
    detect_complaints,
    has_diagnosis_terms,
    sanitize_complaint,
)
from .ontology import has_respiratory_code, visit_label
from .random_state import WorkerAwareRandom

# Complaint tokens that make a visit eligible for the respiratory cohort.
RESPIRATORY_COMPLAINTS = frozenset({"cough", "shortness_of_breath", "wheeze", "sputum", "haemoptysis",
                                    "sore_throat"})

COHORT_COLUMNS = ("subject_id", "stay_id", "age", "sex", "resp_rate", "spo2", "temperature", "heart_rate",
                  "sbp", "chief_complaint", "label", "icd_codes")


def has_respiratory_complaint(text: str) -> bool:
    return bool(detect_complaints(sanitize_complaint(text)) & RESPIRATORY_COMPLAINTS)


def row_has_respiratory_complaint(complaints: str, chief_complaint: str) -> bool:
    """Checklist complaints (NHAMCS) or keywords in the free-text chief complaint (MIMIC-IV-ED)."""
    tokens = {c for c in str(complaints or "").split(";") if c} | detect_complaints(sanitize_complaint(chief_complaint))
    return bool(tokens & RESPIRATORY_COMPLAINTS)


def has_covid_code(icd_codes: str) -> bool:
    """COVID-19 (ICD-10 U07.x) sits outside the J chapter, so the ontology would call such a visit 'normal'."""
    return any(item.split(":")[0].startswith("U07") for item in str(icd_codes or "").split(";"))


def apply_cohort_policy(frame, require_respiratory_complaint: bool = True, covid_as_other: bool = True):
    """Makes the label meaning consistent with the clinical question 'a patient arrives with a breathing complaint'.

    require_respiratory_complaint: keep only visits that present with a respiratory complaint. Without this rule a
        visit that has no respiratory complaint can never be 'normal' (a normal visit must have one), so the model
        could read the label from the missing complaint.
    covid_as_other: a visit labelled 'normal' that carries a COVID-19 code is an acute respiratory infection and is
        relabelled 'other respiratory' (visits with a pneumonia or COPD label keep it).
    """
    out = frame.copy()
    if require_respiratory_complaint:
        keep = [row_has_respiratory_complaint(c, t) for c, t in zip(out["complaints"], out["chief_complaint"])]
        out = out[keep]
    if covid_as_other:
        covid = out["icd_codes"].map(has_covid_code)
        out.loc[covid & (out["label"] == 0), "label"] = 3
    return out.reset_index(drop=True)


def _table(root: Path, name: str):
    import pandas as pd

    for candidate in (f"{name}.csv.gz", f"{name}.csv"):
        for path in (root / candidate, root / "ed" / candidate, *sorted(root.rglob(candidate))):
            if path.exists():
                return pd.read_csv(path, low_memory=False)
    raise FileNotFoundError(f"{name}.csv(.gz) not found under {root}")


def build_mimic_ed_cohort(ed_root: str | Path, patients_csv: str | Path | None = None):
    """Visits with a respiratory complaint or a respiratory ICD code, labelled with the common ontology.

    Age is only available through the MIMIC-IV `patients` table (anchor_age, anchor_year); without it the
    age field stays empty and simply produces no token.
    """
    import pandas as pd

    root = Path(ed_root)
    stays = _table(root, "edstays")[["subject_id", "stay_id", "intime", "gender"]]
    triage = _table(root, "triage")
    diagnosis = _table(root, "diagnosis")

    diagnosis["pair"] = list(zip(diagnosis["icd_code"].astype(str).str.strip(), diagnosis["icd_version"].astype(int)))
    codes = diagnosis.groupby("stay_id")["pair"].agg(list)

    frame = triage.merge(stays, on=["subject_id", "stay_id"], how="left")
    frame["codes"] = frame["stay_id"].map(codes)
    frame["codes"] = frame["codes"].apply(lambda v: v if isinstance(v, list) else [])
    frame["chiefcomplaint"] = frame["chiefcomplaint"].fillna("").astype(str)
    eligible = frame["chiefcomplaint"].map(has_respiratory_complaint) | frame["codes"].map(has_respiratory_code)
    frame = frame[eligible].copy()
    frame["label"] = frame["codes"].map(visit_label)

    frame["age"] = float("nan")
    if patients_csv:
        patients = pd.read_csv(patients_csv, usecols=["subject_id", "anchor_age", "anchor_year"])
        frame = frame.merge(patients, on="subject_id", how="left")
        year = pd.to_datetime(frame["intime"], errors="coerce").dt.year
        frame["age"] = frame["anchor_age"] + (year - frame["anchor_year"])

    out = pd.DataFrame({
        "subject_id": frame["subject_id"],
        "stay_id": frame["stay_id"],
        "age": frame["age"],
        "sex": frame["gender"],
        "resp_rate": frame["resprate"],
        "spo2": frame["o2sat"],
        "temperature": frame["temperature"],
        "heart_rate": frame["heartrate"],
        "sbp": frame["sbp"],
        "chief_complaint": frame["chiefcomplaint"],
        "label": frame["label"].astype(int),
        "icd_codes": frame["codes"].map(lambda pairs: ";".join(f"{c}:{v}" for c, v in pairs)),
    })
    return out.reset_index(drop=True)


def load_cohort(path: str | Path):
    import pandas as pd

    frame = pd.read_csv(path)
    missing = set(COHORT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"cohort file {path} is missing columns {sorted(missing)}")
    frame["chief_complaint"] = frame["chief_complaint"].fillna("").astype(str)
    # Optional columns (NHAMCS cohorts have them; older MIMIC cohort files may not).
    if "complaints" not in frame:
        frame["complaints"] = ""
    frame["complaints"] = frame["complaints"].fillna("").astype(str)
    if "source" not in frame:
        frame["source"] = "mimic_ed"
    if "patient_id" not in frame:
        frame["patient_id"] = frame["subject_id"].map(lambda s: f"mimic_{int(s)}")
    return frame


def _value(row, name: str) -> float | None:
    value = getattr(row, name)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if value != value else value  # NaN check


def row_to_record(row) -> TriageRecord:
    sex = getattr(row, "sex")
    checklist = getattr(row, "complaints", "")
    complaints = tuple(c for c in str(checklist).split(";") if c) if isinstance(checklist, str) else ()
    return TriageRecord(
        age=_value(row, "age"), sex=sex if isinstance(sex, str) else None, resp_rate=_value(row, "resp_rate"),
        spo2=_value(row, "spo2"), temperature_c=_value(row, "temperature"), heart_rate=_value(row, "heart_rate"),
        sbp=_value(row, "sbp"), chief_complaint=str(getattr(row, "chief_complaint") or ""),
        complaints=complaints,
    )


def cohort_summary(frame) -> dict:
    """Statistics of an extracted cohort, for the report: size, classes, missing fields and token counts."""
    tokenizer = ClinicalTokenizer()
    records = [row_to_record(row) for row in frame.itertuples(index=False)]
    lengths = [len(tokenizer.encode(r)) for r in records]
    counts = frame["label"].value_counts().to_dict()
    cleaned = [tokenizer.clean(r) for r in records]
    missing = {name: round(100.0 * sum(c[name] is None for c in cleaned) / max(len(cleaned), 1), 1)
               for name in NUMERIC_FIELDS}
    missing["sex"] = round(100.0 * sum(r.sex is None for r in records) / max(len(records), 1), 1)
    return {
        "visits": int(len(frame)),
        "split_groups": int(frame["patient_id"].nunique() if "patient_id" in frame else frame["subject_id"].nunique()),
        "years": ({int(k): int(v) for k, v in frame["year"].value_counts().sort_index().items()}
                  if "year" in frame else {}),
        "sources": {str(k): int(v) for k, v in frame.get("source", frame["subject_id"].map(lambda _: "mimic_ed")).value_counts().items()},
        "label_counts": {CLASS_NAMES[k]: int(counts.get(k, 0)) for k in range(len(CLASS_NAMES))},
        "missing_or_implausible_percent": missing,
        "complaints_naming_a_diagnosis_percent": round(
            100.0 * sum(has_diagnosis_terms(r.chief_complaint) for r in records) / max(len(records), 1), 1),
        "tokens_per_record": {"mean": round(sum(lengths) / max(len(lengths), 1), 2),
                              "min": min(lengths, default=0), "max": max(lengths, default=0),
                              "empty_records": int(sum(n == 0 for n in lengths))},
    }


def drop_fields(record: TriageRecord, p: float, rng) -> TriageRecord:
    """Training augmentation: hides each vital sign, age and sex with probability p, as when a device
    or a field is unavailable at a rural clinic. The chief complaint is always kept."""
    if p <= 0:
        return record
    changes = {name: None for name in (*NUMERIC_FIELDS, "sex") if rng.random() < p}
    return replace(record, **changes) if changes else record


class TriageDataset(Dataset):
    """Each item holds the student's token ids and the teacher's text version of the same record.

    With `train=True`, fields are hidden at random (`field_dropout`). Student and teacher always see the
    same, possibly reduced, record.
    """

    def __init__(self, frame, tokenizer: ClinicalTokenizer | None = None, train: bool = False,
                 field_dropout: float = 0.0, seed: int = 0) -> None:
        self.tokenizer = tokenizer or ClinicalTokenizer()
        rows = list(frame.itertuples(index=False))
        self.records = [row_to_record(row) for row in rows]
        self._labels = [int(row.label) for row in rows]
        self._patients = [str(getattr(row, "patient_id", f"mimic_{int(row.subject_id)}")) for row in rows]
        self._sources = [str(getattr(row, "source", "mimic_ed")) for row in rows]
        self.train = train
        self.field_dropout = field_dropout
        self._random = WorkerAwareRandom(seed)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> list[int]:
        return self._labels

    def patient_ids(self) -> list[str]:
        return self._patients

    def sources(self) -> list[str]:
        return self._sources

    def __getitem__(self, i: int) -> dict:
        record = self.records[i]
        if self.train:
            record = drop_fields(record, self.field_dropout, self._random.get())
        return {
            "ids": torch.tensor(self.tokenizer.encode(record), dtype=torch.long),
            "text": self.tokenizer.serialize(record),
            "label": self._labels[i],
            "quality": torch.tensor(self.tokenizer.quality_features(record), dtype=torch.float32),
            "patient_id": self._patients[i],
            "source": self._sources[i],
        }
