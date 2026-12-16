"""Reads the preprocessed 5-second chunks of the audio pipeline (metadata.csv + <split>/<file>.wav).

The audio pipeline (Furqan's `audio_pipeline/code`) cuts ICBHI, KAUH and BRACETS recordings into 5 s chunks at 16 kHz and
writes one metadata row per chunk. This adapter lets the ternary training pipeline use that curated, multi-dataset
material directly. Two things are handled here on purpose:

* **Class order.** That pipeline numbers the classes 0 healthy, 1 COPD, 2 pneumonia, 3 other; this project's ontology is
  0 normal, 1 pneumonia, 2 COPD, 3 other. `to_ontology_label` converts, so pneumonia and COPD are never swapped.
* **Patient ids** are prefixed with the dataset, so ids of different datasets cannot collide.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import AudioConfig
from ..constants import IGNORE_INDEX
from ..preprocessing.audio import AudioAugment, audio_quality_features, bandpass, fit_length
from .audio_datasets import AUDIO_SOURCES, band_of, source_index
from .ontology import COPD, NORMAL, OTHER, PNEUMONIA
from .random_state import WorkerAwareRandom

# chunk-pipeline label -> ontology label
CHUNK_LABELS = {0: NORMAL, 1: COPD, 2: PNEUMONIA, 3: OTHER}
REQUIRED_COLUMNS = ("filename", "patient_id", "label", "split", "valid_samples")


def to_ontology_label(chunk_label: int) -> int:
    return CHUNK_LABELS[int(chunk_label)]


def infer_source(patient_id: str, source_dataset: str | None = None) -> str:
    """Dataset of a chunk: the `source_dataset` column when present, otherwise from the patient id prefix."""
    if source_dataset and str(source_dataset).lower() != "nan":
        return str(source_dataset).lower()
    text = str(patient_id).upper()
    for prefix, name in (("KAUH", "kauh"), ("BRACETS", "bracets"), ("TR_", "tr")):
        if text.startswith(prefix):
            return name
    return "icbhi"


@dataclass
class ChunkRecord:
    path: Path
    patient_id: str
    label: int
    source: str
    split: str          # the split folder the file lives in (not the split used for training)
    valid_samples: int


def scan_audio_chunks(csv_path: str | Path, data_dir: str | Path, num_classes: int = 4) -> list[ChunkRecord]:
    import pandas as pd

    table = pd.read_csv(csv_path)
    missing = set(REQUIRED_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns {sorted(missing)}")
    data_dir = Path(data_dir)
    sources = table["source_dataset"] if "source_dataset" in table else [None] * len(table)
    records = []
    for row, source_dataset in zip(table.itertuples(index=False), sources):
        if int(row.label) not in CHUNK_LABELS:
            continue
        label = to_ontology_label(row.label)
        if label >= num_classes:
            continue
        source = infer_source(str(row.patient_id), source_dataset)
        records.append(ChunkRecord(path=data_dir / str(row.split) / str(row.filename),
                                   patient_id=f"{source}:{row.patient_id}", label=label, source=source,
                                   split=str(row.split), valid_samples=int(row.valid_samples)))
    return records


def read_chunk(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), int(rate)
    except ImportError:
        from scipy.io import wavfile

        rate, data = wavfile.read(str(path))
        data = data.astype(np.float32) / (np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1.0)
        return (data.mean(axis=1) if data.ndim == 2 else data), int(rate)


class ProcessedChunkDataset(Dataset):
    """One item per 5 s chunk, shaped like `LungSoundDataset` items so every phase can use it."""

    def __init__(self, records: list[ChunkRecord], cfg: AudioConfig, train: bool = False,
                 augment: AudioAugment | None = None, seed: int = 0) -> None:
        self.records = records
        self.cfg = cfg
        self.train = train
        self.augment = augment
        self.window = cfg.window_samples
        self._random = WorkerAwareRandom(seed)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> list[int]:
        return [r.label for r in self.records]

    def patient_ids(self) -> list[str]:
        return [r.patient_id for r in self.records]

    def sources(self) -> list[str]:
        return [r.source for r in self.records]

    def __getitem__(self, i: int) -> dict:
        record = self.records[i]
        signal, rate = read_chunk(record.path)
        if rate != self.cfg.sample_rate:
            raise ValueError(f"{record.path} has sample rate {rate}, expected {self.cfg.sample_rate}")
        valid = max(1, min(record.valid_samples, len(signal)))
        clip = signal[:valid]
        band = band_of(self.cfg)
        if band is not None:
            clip = bandpass(clip, rate, band[0], band[1])
        if self.train and self.augment is not None:
            clip = self.augment(clip, self._random.get())
        clip = fit_length(clip, self.window)  # repeats a short chunk instead of padding it with silence
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32)),
            "label": record.label,
            "cycle_label": IGNORE_INDEX,
            "quality": torch.from_numpy(audio_quality_features(clip, rate, valid / rate)),
            "patient_id": record.patient_id,
            "source": record.source,
            "source_id": source_index(record.source),
        }


__all__ = ["AUDIO_SOURCES", "CHUNK_LABELS", "ChunkRecord", "ProcessedChunkDataset", "infer_source", "scan_audio_chunks",
           "to_ontology_label"]
