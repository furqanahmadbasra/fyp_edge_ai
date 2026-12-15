"""Input-quality checks shown to the user: is each input good enough to judge?

These are fixed rules on the raw input, independent of any model, so they work before the reliability heads are
trained. An input is "poor" when it fails a rule that makes a judgement on it unsafe; "notes" are minor gaps
that are reported but do not make the input poor. The engine never drops an input because of its quality: it
reports it and refers the case (see DiagnosisEngine.diagnose).

Where the thresholds come from:
* Audio: physical failures only (too short for one analysis window, silent, clipped). They have NOT yet been
  checked against real stethoscope recordings, because none are stored in the repository.
* Radiograph: the image pipeline's own rules (Malik_Hassaan/image_pipeline/step2_quality: smallest side 256
  pixels, pixel standard deviation 5), plus a colour check (a radiograph is greyscale) and a mostly-black /
  mostly-white check. Not yet checked against real radiographs either.
* Triage record: the text branch was trained only on adults (18 or older) who arrived with a respiratory
  complaint (NHAMCS cohort policy), so a record outside that population is poor. Fewer than 4 of the 7
  structured fields is also poor: in the 14,127-visit training cohort only 314 visits (2.2 %) had so few.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..data.text_datasets import RESPIRATORY_COMPLAINTS
from ..models.text.tokenizer import ClinicalTokenizer, TriageRecord, sex_token

GOOD, POOR = "good", "poor"

# audio (raw signal in [-1, 1], before resampling and normalisation)
SILENT_RMS = 1e-4            # about -80 dBFS: nothing was recorded
CLIP_LEVEL = 0.999           # a sample at full scale
MAX_CLIPPED_FRACTION = 0.01  # more than 1 % of samples at full scale
FRAME_S = 0.025
SILENT_FRAME_DB = 50.0       # a frame this far below the loudest frame counts as silence
MAX_SILENT_FRACTION = 0.5
# radiograph (8-bit greyscale before CLAHE)
MIN_IMAGE_SIDE = 256
BLANK_STD = 5.0
MAX_EXTREME_FRACTION = 0.8   # share of pixels that are almost black (<10) or almost white (>245)
COLOUR_SPREAD = 10.0         # mean difference between the colour channels of a colour photograph
# triage record
STRUCTURED_FIELDS = 7        # age, sex, respiratory rate, SpO2, temperature, heart rate, systolic BP
MIN_STRUCTURED_FIELDS = 4
MIN_AGE = 18
FIELD_NAMES = {"age": "age", "resp_rate": "respiratory rate", "spo2": "SpO2", "temperature_c": "temperature",
               "heart_rate": "heart rate", "sbp": "systolic blood pressure"}


@dataclass
class InputQuality:
    status: str = GOOD
    issues: list[str] = field(default_factory=list)   # reasons the input is poor
    notes: list[str] = field(default_factory=list)    # minor gaps; the input stays good
    measures: dict[str, float] = field(default_factory=dict)

    def poor(self, message: str) -> None:
        self.issues.append(message)
        self.status = POOR

    def as_dict(self) -> dict:
        return asdict(self)


def to_float_audio(data: np.ndarray) -> np.ndarray:
    """Integer PCM -> float in [-1, 1]; float input is returned as float32 unchanged."""
    data = np.asarray(data)
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(data.dtype, np.integer):
        return data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    return data.astype(np.float32)


def check_audio(signal: np.ndarray, sample_rate: int, min_seconds: float) -> InputQuality:
    """Raw mono recording (float, full scale 1.0) at its own sample rate."""
    q = InputQuality()
    x = np.asarray(signal, dtype=np.float64)
    duration = len(x) / float(sample_rate) if sample_rate > 0 else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    peak = float(np.abs(x).max()) if len(x) else 0.0
    # clipping is only measurable when the signal is on a [-1, 1] scale
    clipped = float(np.mean(np.abs(x) >= CLIP_LEVEL)) if 0.0 < peak <= 1.0 else 0.0
    frame = max(1, int(FRAME_S * sample_rate))
    usable = (len(x) // frame) * frame
    if usable:
        energies_db = 10 * np.log10((x[:usable].reshape(-1, frame) ** 2).mean(axis=1) + 1e-20)
        silent = float(np.mean(energies_db < energies_db.max() - SILENT_FRAME_DB))
    else:
        silent = 1.0
    q.measures = {"duration_s": round(duration, 2), "rms_dbfs": round(20 * np.log10(rms + 1e-12), 1),
                  "clipped_percent": round(100 * clipped, 2), "silent_percent": round(100 * silent, 1)}
    if duration < min_seconds:
        q.poor(f"recording is {duration:.1f} s long; at least {min_seconds:.0f} s (one analysis window) is needed")
    if rms < SILENT_RMS:
        q.poor("recording is silent or nearly silent: check the stethoscope connection")
    else:
        if clipped > MAX_CLIPPED_FRACTION:
            q.poor(f"recording is clipped ({100 * clipped:.1f} % of samples at full scale): lower the gain")
        if silent > MAX_SILENT_FRACTION:
            q.poor(f"{100 * silent:.0f} % of the recording is silent: check stethoscope contact")
    return q


def colour_spread(image: np.ndarray) -> float:
    """Mean difference between the largest and smallest colour channel; 0 for a greyscale image."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return 0.0
    rgb = arr[..., :3].astype(np.float32)
    return float((rgb.max(axis=2) - rgb.min(axis=2)).mean())


def check_image(gray: np.ndarray, spread: float = 0.0) -> InputQuality:
    """8-bit greyscale radiograph before contrast enhancement; `spread` from colour_spread() of the original."""
    q = InputQuality()
    g = np.asarray(gray)
    h, w = g.shape[:2]
    std = float(g.std())
    extreme = float(np.mean((g < 10) | (g > 245)))
    q.measures = {"height_px": float(h), "width_px": float(w), "pixel_std": round(std, 1),
                  "black_or_white_percent": round(100 * extreme, 1), "colour_spread": round(spread, 1)}
    if min(h, w) < MIN_IMAGE_SIDE:
        q.poor(f"image is {w} x {h} pixels; the smaller side must be at least {MIN_IMAGE_SIDE}")
    if std < BLANK_STD:
        q.poor("image is blank or almost uniform")
    elif extreme > MAX_EXTREME_FRACTION:
        q.poor(f"{100 * extreme:.0f} % of pixels are black or white: over- or under-exposed, or not a radiograph")
    if spread > COLOUR_SPREAD:
        q.poor("image is in colour; a radiograph is greyscale (is this a photograph?)")
    return q


def _entered(value) -> bool:
    return value is not None and not (isinstance(value, float) and value != value)  # None and NaN are "not entered"


def check_record(record: TriageRecord, tokenizer: ClinicalTokenizer) -> InputQuality:
    q = InputQuality()
    raw = {name: getattr(record, name) for name in FIELD_NAMES}
    clean = tokenizer.clean(record)
    sex_ok = sex_token(record.sex) is not None
    present = sum(v is not None for v in clean.values()) + int(sex_ok)
    complaints = set(tokenizer.complaints(record))
    q.measures = {"fields_present": float(present), "fields_total": float(STRUCTURED_FIELDS),
                  "respiratory_complaint": float(bool(complaints & RESPIRATORY_COMPLAINTS))}
    if clean["age"] is not None and clean["age"] < MIN_AGE:
        q.poor(f"patient is {clean['age']:.0f} years old; the text model was trained on adults (18 or older) only")
    if not complaints & RESPIRATORY_COMPLAINTS:
        q.poor("no respiratory complaint (cough, breathlessness, wheeze, sputum, coughing blood or sore throat) "
               "was entered; the text model was trained only on patients with one")
    if present < MIN_STRUCTURED_FIELDS:
        q.poor(f"only {present} of {STRUCTURED_FIELDS} structured fields (age, sex and five vital signs) are usable")
    for name, label in FIELD_NAMES.items():
        if clean[name] is None and _entered(raw[name]):
            q.notes.append(f"{label} value {raw[name]} is outside the plausible range and was ignored")
    missing = [FIELD_NAMES[n] for n in ("spo2", "resp_rate", "temperature_c") if not _entered(raw[n])]
    if missing:
        q.notes.append("not entered: " + ", ".join(missing))
    if record.sex and not sex_ok:
        q.notes.append(f"sex '{record.sex}' was not recognised and was ignored")
    return q
