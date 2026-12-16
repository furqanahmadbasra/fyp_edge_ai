"""Clinical tokenizer: a triage record becomes at most 16 tokens from a fixed 32-token vocabulary.

Every numeric vital sign maps to one token for its band, complaint keywords come from the checklist or
from the chief-complaint text, and a missing field simply produces no token. Thresholds are for adults,
because the training cohort (MIMIC-IV-ED) contains adult emergency visits.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass

PAD = "[PAD]"
AGE_TOKENS = ("age_18_39", "age_40_64", "age_65_plus")
SEX_TOKENS = ("sex_female", "sex_male")
RR_TOKENS = ("rr_below_12", "rr_12_20", "rr_21_29", "rr_30_plus")
SPO2_TOKENS = ("spo2_94_plus", "spo2_90_93", "spo2_below_90")
TEMP_TOKENS = ("temp_below_36", "temp_36_37_9", "temp_38_plus")
HR_TOKENS = ("hr_below_60", "hr_60_100", "hr_above_100")
SBP_TOKENS = ("sbp_below_90", "sbp_90_139", "sbp_140_plus")
COMPLAINT_TOKENS = ("cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum",
                    "haemoptysis", "sore_throat", "confusion")
OTHER_COMPLAINT = "other_complaint"

VOCAB: tuple[str, ...] = ((PAD,) + AGE_TOKENS + SEX_TOKENS + RR_TOKENS + SPO2_TOKENS + TEMP_TOKENS
                          + HR_TOKENS + SBP_TOKENS + COMPLAINT_TOKENS + (OTHER_COMPLAINT,))
TOKEN_TO_ID = {token: index for index, token in enumerate(VOCAB)}

# Scheme "v2": finer bands for the same fields. Every cut-off of scheme "v1" is kept (age 65, respiratory rate
# 12/21/30, SpO2 90/94, temperature 36/38, heart rate 60/101, systolic BP 90/140) and extra cut-offs are added
# between them. Fixed in advance and checked on validation data: trees on v1 tokens lose about 3 points of
# macro-F1 against v2, because the 32-token bands throw away information. A value falls into band i when
# edges[i-1] <= value < edges[i].
V2_FIELDS = (("age", "age"), ("resp_rate", "rr"), ("spo2", "spo2"), ("temperature_c", "temp"),
             ("heart_rate", "hr"), ("sbp", "sbp"))
V2_EDGES = {
    "age": (30, 40, 50, 65, 75),
    "resp_rate": (12, 16, 21, 25, 30),
    "spo2": (88, 90, 92, 94, 96),
    "temperature_c": (36.0, 36.6, 37.0, 37.5, 38.0, 39.0),
    "heart_rate": (60, 75, 90, 101, 115),
    "sbp": (90, 110, 130, 140, 160),
}
TOKEN_SCHEMES = ("v1", "v2")


def v2_band_names(prefix: str, edges: tuple[float, ...]) -> tuple[str, ...]:
    middle = [f"{prefix}_{lo:g}_{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]
    return (f"{prefix}_lt{edges[0]:g}", *middle, f"{prefix}_ge{edges[-1]:g}")


def build_vocab(scheme: str) -> tuple[str, ...]:
    if scheme == "v1":
        return VOCAB
    if scheme != "v2":
        raise ValueError(f"unknown token scheme {scheme!r}; expected one of {TOKEN_SCHEMES}")
    bands = {field: v2_band_names(prefix, V2_EDGES[field]) for field, prefix in V2_FIELDS}
    return ((PAD,) + bands["age"] + SEX_TOKENS + bands["resp_rate"] + bands["spo2"] + bands["temperature_c"]
            + bands["heart_rate"] + bands["sbp"] + COMPLAINT_TOKENS + (OTHER_COMPLAINT,))


PLAUSIBLE_RANGES = {
    "age": (0.0, 120.0),
    "resp_rate": (1.0, 80.0),
    "spo2": (50.0, 100.0),
    "temperature_c": (30.0, 45.0),
    "heart_rate": (20.0, 250.0),
    "sbp": (40.0, 300.0),
}
NUMERIC_FIELDS = ("age", "resp_rate", "spo2", "temperature_c", "heart_rate", "sbp")

COMPLAINT_PATTERNS = {
    "cough": r"\bcough",
    "shortness_of_breath": r"\bsob\b|short(ness)? of breath|\bdyspn|\bdifficulty breathing|\bbreathless|\bdoe\b"
                           r"|\brespiratory distress|\bresp distress",
    "fever": r"\bfever|\bfebrile|\bpyrexia|\bchills\b",
    "chest_pain": r"\bchest pain|\bcp\b|\bchest tightness|\bpleuritic",
    "wheeze": r"\bwheez",
    "sputum": r"\bsputum|\bphlegm|\bproductive cough",
    "haemoptysis": r"\bha?emoptysis|\bcough(ing)? (up )?blood",
    "sore_throat": r"\bsore throat|\bthroat pain",
    "confusion": r"\bconfus|\baltered mental|\bams\b|\bdelirium|\bletharg",
}
COMPLAINT_PATTERNS["shortness_of_breath"] += r"|\bdifficulty in breathing|\bdifficult breathing|\btrouble breathing|\bdib\b|\bsoa\b"
_COMPILED = {token: re.compile(pattern) for token, pattern in COMPLAINT_PATTERNS.items()}

# Chief complaints sometimes name a diagnosis ("PNA", "COPD exacerbation"). Those words are removed before
# tokenisation and before the teacher reads the text, so neither model can read the label from the input,
# and the input matches a rural checklist, which records symptoms rather than diagnoses.
DIAGNOSIS_TERMS = re.compile(
    r"\b(pneumonia|pna|copd|emphysema|asthma(tic)?|bronchitis|bronchiolitis|bronchiectasis|pharyngitis|"
    r"tonsillitis|laryngitis|sinusitis|uri|urti|lrti|influenza|flu|covid(-?19)?|pleural effusion|effusion|"
    r"pulmonary fibrosis|fibrosis|atelectasis|tuberculosis|tb)\b(\s+(exacerbation|exac|flare))?",
    re.IGNORECASE)


def sanitize_complaint(text: str) -> str:
    """Removes diagnosis words from a chief complaint; parts left empty are dropped.

    'COPD EXACERBATION, SOB' -> 'SOB';  'PNA' -> ''.
    """
    parts = re.split(r"\s*[,;/]\s*", text or "")
    kept = [re.sub(r"\s{2,}", " ", DIAGNOSIS_TERMS.sub(" ", p)).strip(" -") for p in parts]
    return ", ".join(p for p in kept if p)


def has_diagnosis_terms(text: str) -> bool:
    return bool(DIAGNOSIS_TERMS.search(text or ""))


@dataclass
class TriageRecord:
    age: float | None = None
    sex: str | None = None
    resp_rate: float | None = None
    spo2: float | None = None
    temperature_c: float | None = None
    heart_rate: float | None = None
    sbp: float | None = None
    chief_complaint: str = ""
    complaints: tuple[str, ...] = ()


def fahrenheit_to_celsius(value: float) -> float:
    return (value - 32.0) * 5.0 / 9.0


def normalize_temperature(value: float | None) -> float | None:
    """MIMIC-IV-ED records temperature in Fahrenheit; values above 45 are treated as Fahrenheit."""
    if value is None or _is_missing(value):
        return None
    return fahrenheit_to_celsius(value) if value > 45.0 else float(value)


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def clean_value(field_name: str, value: float | None) -> float | None:
    """Returns the value if it is present and physiologically plausible, otherwise None."""
    if _is_missing(value):
        return None
    low, high = PLAUSIBLE_RANGES[field_name]
    value = float(value)
    return value if low <= value <= high else None


def age_token(age: float | None) -> str | None:
    if age is None or age < 18:
        return None
    return AGE_TOKENS[0] if age < 40 else AGE_TOKENS[1] if age < 65 else AGE_TOKENS[2]


def sex_token(sex: str | None) -> str | None:
    if not sex:
        return None
    s = sex.strip().lower()
    if s in {"f", "female", "woman"}:
        return SEX_TOKENS[0]
    if s in {"m", "male", "man"}:
        return SEX_TOKENS[1]
    return None


def rr_token(rr: float | None) -> str | None:
    if rr is None:
        return None
    return RR_TOKENS[0] if rr < 12 else RR_TOKENS[1] if rr <= 20 else RR_TOKENS[2] if rr < 30 else RR_TOKENS[3]


def spo2_token(spo2: float | None) -> str | None:
    if spo2 is None:
        return None
    return SPO2_TOKENS[0] if spo2 >= 94 else SPO2_TOKENS[1] if spo2 >= 90 else SPO2_TOKENS[2]


def temperature_token(temp_c: float | None) -> str | None:
    if temp_c is None:
        return None
    return TEMP_TOKENS[0] if temp_c < 36.0 else TEMP_TOKENS[1] if temp_c < 38.0 else TEMP_TOKENS[2]


def hr_token(hr: float | None) -> str | None:
    if hr is None:
        return None
    return HR_TOKENS[0] if hr < 60 else HR_TOKENS[1] if hr <= 100 else HR_TOKENS[2]


def sbp_token(sbp: float | None) -> str | None:
    if sbp is None:
        return None
    return SBP_TOKENS[0] if sbp < 90 else SBP_TOKENS[1] if sbp < 140 else SBP_TOKENS[2]


def detect_complaints(text: str) -> set[str]:
    lowered = (text or "").lower()
    return {token for token, pattern in _COMPILED.items() if pattern.search(lowered)}


class ClinicalTokenizer:
    pad_id = 0

    def __init__(self, max_tokens: int = 16, scheme: str = "v1") -> None:
        self.max_tokens = max_tokens
        self.scheme = scheme
        self.vocab = build_vocab(scheme)
        self._ids = {token: index for index, token in enumerate(self.vocab)}
        self._v2_names = {field: v2_band_names(prefix, V2_EDGES[field]) for field, prefix in V2_FIELDS}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def clean(self, record: TriageRecord) -> dict[str, float | None]:
        values = {name: getattr(record, name) for name in NUMERIC_FIELDS}
        values["temperature_c"] = normalize_temperature(values["temperature_c"])
        return {name: clean_value(name, value) for name, value in values.items()}

    def complaints(self, record: TriageRecord) -> list[str]:
        unknown = set(record.complaints) - set(COMPLAINT_TOKENS)
        if unknown:
            raise ValueError(f"unknown checklist complaints: {sorted(unknown)}")
        complaint = sanitize_complaint(record.chief_complaint)
        found = set(record.complaints) | detect_complaints(complaint)
        ordered = [token for token in COMPLAINT_TOKENS if token in found]
        if not ordered and complaint:
            ordered = [OTHER_COMPLAINT]
        return ordered

    def _v2_token(self, field: str, value: float | None) -> str | None:
        if value is None or (field == "age" and value < 18):
            return None
        return self._v2_names[field][bisect_right(V2_EDGES[field], value)]

    def tokens(self, record: TriageRecord) -> list[str]:
        v = self.clean(record)
        if self.scheme == "v2":
            age, rr, spo2, temp, hr, sbp = (self._v2_token(f, v[f]) for f, _ in V2_FIELDS)
        else:
            age, rr, spo2, temp, hr, sbp = (age_token(v["age"]), rr_token(v["resp_rate"]), spo2_token(v["spo2"]),
                                            temperature_token(v["temperature_c"]), hr_token(v["heart_rate"]),
                                            sbp_token(v["sbp"]))
        fields = [age, sex_token(record.sex), rr, spo2, temp, hr, sbp]
        return ([token for token in fields if token] + self.complaints(record))[: self.max_tokens]

    def encode(self, record: TriageRecord) -> list[int]:
        return [self._ids[token] for token in self.tokens(record)]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.vocab[i] for i in ids if i != self.pad_id]

    def pad(self, sequences: list[list[int]]) -> tuple[list[list[int]], list[list[bool]]]:
        length = max(1, max((len(s) for s in sequences), default=1))
        ids = [s + [self.pad_id] * (length - len(s)) for s in sequences]
        mask = [[True] * len(s) + [False] * (length - len(s)) for s in sequences]
        return ids, mask

    def quality_features(self, record: TriageRecord) -> list[float]:
        """Six input-quality measures used by the text reliability head."""
        v = self.clean(record)
        present = [value is not None for value in v.values()] + [sex_token(record.sex) is not None]
        complaints = [c for c in self.complaints(record) if c != OTHER_COMPLAINT]
        return [
            sum(present) / len(present),
            len(complaints) / len(COMPLAINT_TOKENS),
            float(bool(sanitize_complaint(record.chief_complaint)) or bool(record.complaints)),
            float(v["spo2"] is not None),
            float(v["resp_rate"] is not None),
            float(v["temperature_c"] is not None),
        ]

    def serialize(self, record: TriageRecord) -> str:
        """Readable text version of the record with raw values, used as input to the teacher."""
        v = self.clean(record)
        head = []
        if v["age"] is not None:
            head.append(f"Age {v['age']:.0f}")
        if sex_token(record.sex):
            head.append("female" if sex_token(record.sex) == SEX_TOKENS[0] else "male")
        vitals = []
        for label, key, unit in (("Respiratory rate", "resp_rate", ""), ("SpO2", "spo2", "%"),
                                 ("temperature", "temperature_c", " C"), ("heart rate", "heart_rate", ""),
                                 ("systolic BP", "sbp", "")):
            if v[key] is not None:
                value = f"{v[key]:.1f}" if key == "temperature_c" else f"{v[key]:.0f}"
                vitals.append(f"{label} {value}{unit}")
        text = sanitize_complaint(record.chief_complaint)
        complaint = ", ".join([c.replace("_", " ") for c in record.complaints] + ([text] if text else []))
        parts = []
        if head:
            parts.append(", ".join(head) + ".")
        if vitals:
            parts.append(", ".join(vitals) + ".")
        if complaint:
            parts.append(f"Chief complaint: {complaint}.")
        return " ".join(parts) or "No triage information recorded."
