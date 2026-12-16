"""Lung sound datasets: ICBHI 2017 and KAUH, cut into fixed 5-second windows or single respiratory cycles."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import AudioConfig
from ..constants import IGNORE_INDEX
from ..preprocessing.audio import (
    AudioAugment,
    audio_duration,
    audio_quality_features,
    fit_length,
    load_waveform,
    window_starts,
)
from .ontology import icbhi_label, kauh_label
from .random_state import WorkerAwareRandom

def band_of(cfg: AudioConfig) -> tuple[float, float] | None:
    return (cfg.bandpass_low_hz, cfg.bandpass_high_hz) if cfg.bandpass_high_hz > 0 else None


AUDIO_SOURCES = ("icbhi", "kauh", "bracets", "tr")


def source_index(name: str) -> int:
    """Index of a dataset name (for the adversarial head); IGNORE_INDEX when the dataset is not listed."""
    return AUDIO_SOURCES.index(name) if name in AUDIO_SOURCES else IGNORE_INDEX


Cycle = tuple[float, float, bool, bool]  # start s, end s, crackle, wheeze


@dataclass
class AudioRecord:
    path: Path
    patient_id: str
    label: int
    source: str
    duration: float
    official_split: str | None = None
    cycles: tuple[Cycle, ...] = ()
    meta: dict = field(default_factory=dict)


def cycle_class(crackle: bool, wheeze: bool) -> int:
    """ICBHI cycle classes: 0 normal, 1 crackle, 2 wheeze, 3 both."""
    return int(crackle) + 2 * int(wheeze)


def _find(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.exists():
        return direct
    return next(iter(sorted(root.rglob(name))), None)


# ----- ICBHI 2017 -----

def read_icbhi_cycles(path: Path) -> tuple[Cycle, ...]:
    cycles = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 4:
            cycles.append((float(parts[0]), float(parts[1]), parts[2] == "1", parts[3] == "1"))
    return tuple(cycles)


def scan_icbhi(root: str | Path) -> list[AudioRecord]:
    """Reads the ICBHI database: WAV files with cycle annotations, the diagnosis list and the official split."""
    root = Path(root)
    diagnosis_file = _find(root, "ICBHI_Challenge_diagnosis.txt")
    if diagnosis_file is None:
        raise FileNotFoundError(f"ICBHI_Challenge_diagnosis.txt not found under {root}")
    diagnoses = dict(line.split()[:2] for line in diagnosis_file.read_text(encoding="utf-8").splitlines()
                     if len(line.split()) >= 2)
    split_file = _find(root, "ICBHI_challenge_train_test.txt")
    official = {}
    if split_file is not None:
        official = dict(line.split()[:2] for line in split_file.read_text(encoding="utf-8").splitlines()
                        if len(line.split()) >= 2)

    records = []
    for wav in sorted(root.rglob("*.wav")):
        patient = wav.stem.split("_")[0]
        label = icbhi_label(diagnoses.get(patient, ""))
        if label is None:
            continue
        annotation = wav.with_suffix(".txt")
        records.append(AudioRecord(
            path=wav, patient_id=f"icbhi_{patient}", label=label, source="icbhi",
            duration=audio_duration(wav), official_split=official.get(wav.stem),
            cycles=read_icbhi_cycles(annotation) if annotation.exists() else (),
            meta=dict(zip(("patient", "recording", "location", "mode", "device"), wav.stem.split("_")),
                      diagnosis=diagnoses.get(patient)),
        ))
    return records


# ----- KAUH (Fraiwan et al.) -----

# File names look like "BP1_Asthma,I E W,P L L,70,M.wav": filter (B/D/E), patient number, then the
# diagnosis, sound type, chest location, age and sex separated by commas.
KAUH_NAME = re.compile(r"^(?P<filter>[A-Za-z])P(?P<patient>\d+)[_\s]+(?P<rest>.+)$")


def parse_kauh_name(stem: str) -> dict | None:
    match = KAUH_NAME.match(stem.strip())
    if not match:
        return None
    fields = [part.strip() for part in match.group("rest").split(",")]
    info = {"filter": match.group("filter").upper(), "patient": int(match.group("patient")), "diagnosis": fields[0]}
    if len(fields) >= 5:
        info.update(sound=fields[1], location=fields[2], age=fields[3], sex=fields[4])
    return info


def scan_kauh(root: str | Path) -> list[AudioRecord]:
    """All recordings of one patient (bell, diaphragm and extended filters) share one patient id,
    so they always fall into the same split."""
    records = []
    for wav in sorted(Path(root).rglob("*.wav")):
        info = parse_kauh_name(wav.stem)
        if info is None:
            continue
        label = kauh_label(info["diagnosis"])
        if label is None:
            continue
        records.append(AudioRecord(path=wav, patient_id=f"kauh_{info['patient']}", label=label, source="kauh",
                                   duration=audio_duration(wav), meta=info))
    return records


# ----- dataset -----

class LungSoundDataset(Dataset):
    """Items are 5-second clips.

    unit="window": overlapping windows over each recording (random crops when training).
    unit="cycle": one item per annotated respiratory cycle, repeated to the window length (ICBHI benchmark).
    The cycle label of a window combines the cycles that lie at least half inside it.
    """

    def __init__(self, records: list[AudioRecord], cfg: AudioConfig, unit: str = "window", train: bool = False,
                 augment: AudioAugment | None = None, cache_size: int = 64, seed: int = 0) -> None:
        if unit not in {"window", "cycle"}:
            raise ValueError("unit must be 'window' or 'cycle'")
        self.records = records
        self.cfg = cfg
        self.unit = unit
        self.train = train
        self.augment = augment
        self.window = cfg.window_samples
        self.cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._random = WorkerAwareRandom(seed)
        self.index: list[tuple[int, int]] = []
        for r, record in enumerate(records):
            if unit == "cycle":
                self.index += [(r, c) for c in range(len(record.cycles))]
            else:
                num_samples = int(record.duration * cfg.sample_rate)
                starts = window_starts(num_samples, self.window, cfg.window_overlap)
                self.index += [(r, s) for s in starts]

    def __len__(self) -> int:
        return len(self.index)

    @property
    def labels(self) -> list[int]:
        return [self.records[r].label for r, _ in self.index]

    def patient_ids(self) -> list[str]:
        return [self.records[r].patient_id for r, _ in self.index]

    def sources(self) -> list[str]:
        return [self.records[r].source for r, _ in self.index]

    def _waveform(self, r: int) -> np.ndarray:
        if r in self._cache:
            self._cache.move_to_end(r)
            return self._cache[r]
        signal = load_waveform(self.records[r].path, self.cfg.sample_rate, band_of(self.cfg))
        self._cache[r] = signal
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return signal

    def _window_cycle_label(self, record: AudioRecord, start: int) -> int:
        if not record.cycles:
            return IGNORE_INDEX
        t0 = start / self.cfg.sample_rate
        t1 = t0 + self.cfg.window_seconds
        inside = [c for c in record.cycles
                  if min(c[1], t1) - max(c[0], t0) >= 0.5 * max(c[1] - c[0], 1e-6)]
        if not inside:
            return IGNORE_INDEX
        return cycle_class(any(c[2] for c in inside), any(c[3] for c in inside))

    def __getitem__(self, i: int) -> dict:
        r, position = self.index[i]
        record = self.records[r]
        signal = self._waveform(r)
        sr = self.cfg.sample_rate
        rng = self._random.get()
        if self.unit == "cycle":
            start_s, end_s, crackle, wheeze = record.cycles[position]
            clip = fit_length(signal[int(start_s * sr):max(int(end_s * sr), int(start_s * sr) + 1)], self.window)
            cycle_label = cycle_class(crackle, wheeze)
        else:
            start = position
            if self.train:
                start = rng.randint(0, max(len(signal) - self.window, 0))
            clip = fit_length(signal[start:start + self.window], self.window)
            cycle_label = self._window_cycle_label(record, start)
        if self.train and self.augment is not None:
            clip = self.augment(clip, rng)
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32)),
            "label": record.label,
            "cycle_label": cycle_label,
            "quality": torch.from_numpy(audio_quality_features(clip, sr, record.duration)),
            "patient_id": record.patient_id,
            "source": record.source,
            "source_id": source_index(record.source),
        }
