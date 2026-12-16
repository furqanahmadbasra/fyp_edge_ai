"""Chest radiograph datasets: NIH ChestX-ray14 and the paediatric pneumonia set of Kermany et al."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import ImageConfig
from ..constants import IGNORE_INDEX
from ..preprocessing.image import (
    ImageAugment,
    image_quality_features,
    load_grayscale,
    preprocess_radiograph,
    to_tensor,
)
from .ontology import chestxray14_label, kermany_label
from .random_state import WorkerAwareRandom

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass
class ImageRecord:
    path: Path
    patient_id: str
    label: int
    source: str
    official_split: str | None = None
    meta: dict = field(default_factory=dict)


def _image_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


# ----- ChestX-ray14 -----

def _find_first(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        for candidate in (root / name, *sorted(root.rglob(name))):
            if candidate.exists():
                return candidate
    return None


CXR14_COLUMNS = ("Image Index", "Finding Labels", "Patient ID", "Patient Age", "Patient Gender", "View Position")


CXR14_FINDINGS = ("Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
                  "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")


def findings_vector(finding_labels: str) -> np.ndarray:
    """'A|B' -> 14-element 0/1 vector in CXR14_FINDINGS order ('No Finding' is all zeros)."""
    present = {f.strip() for f in str(finding_labels).split("|")}
    return np.asarray([float(name in present) for name in CXR14_FINDINGS], dtype=np.float32)


def scan_chestxray14(root: str | Path, keep_unmapped: bool = False) -> list[ImageRecord]:
    """Reads Data_Entry_2017(.csv) and the official patient-wise train_val / test lists.

    Images whose findings are all outside the 4-class ontology are skipped, unless `keep_unmapped` is set (used for
    the 14-finding pre-training, which needs every image; their label is IGNORE_INDEX)."""
    import pandas as pd

    root = Path(root)
    entry = _find_first(root, ("Data_Entry_2017_v2020.csv", "Data_Entry_2017.csv"))
    if entry is None:
        raise FileNotFoundError(f"Data_Entry_2017.csv not found under {root}")
    table = pd.read_csv(entry, usecols=list(CXR14_COLUMNS))
    paths = {p.name: p for p in _image_files(root)}

    def read_list(name: str) -> set[str]:
        path = _find_first(root, (name,))
        return set(path.read_text(encoding="utf-8").split()) if path else set()

    test_names = read_list("test_list.txt")
    train_names = read_list("train_val_list.txt")
    records = []
    for name, findings, patient, age, sex, view in table[list(CXR14_COLUMNS)].itertuples(index=False):
        label = chestxray14_label(str(findings))
        if name not in paths or (label is None and not keep_unmapped):
            continue
        if label is None:
            label = IGNORE_INDEX
        split = "test" if name in test_names else "train" if name in train_names else None
        records.append(ImageRecord(
            path=paths[name], patient_id=f"cxr14_{int(patient)}", label=label, source="chestxray14",
            official_split=split, meta={"findings": findings, "age": age, "sex": sex, "view": view},
        ))
    return records


# ----- Kermany paediatric pneumonia -----

PERSON = re.compile(r"^(person\d+)_", re.IGNORECASE)
SERIES = re.compile(r"^(.*IM-\d+)-\d+", re.IGNORECASE)


def kermany_patient(stem: str) -> str:
    """'person12_virus_33' -> 'person12'; 'NORMAL2-IM-0587-0001' -> 'NORMAL2-IM-0587'."""
    for pattern in (PERSON, SERIES):
        match = pattern.match(stem)
        if match:
            return match.group(1).lower()
    return stem.lower()


def scan_kermany(root: str | Path) -> list[ImageRecord]:
    """Folder layout <split>/<NORMAL|PNEUMONIA>/<file>. Patient ids come from the file names."""
    records, seen = [], set()
    for path in _image_files(Path(root)):
        # The Kaggle archive contains a second copy of the tree (chest_xray/chest_xray) and macOS resource forks.
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        key = (path.parent.parent.name.lower(), path.parent.name.upper(), path.name)
        if key in seen:
            continue
        seen.add(key)
        label = kermany_label(path.parent.name)
        if label is None:
            continue
        split = path.parent.parent.name.lower()
        records.append(ImageRecord(
            path=path, patient_id=f"kermany_{kermany_patient(path.stem)}", label=label, source="kermany",
            official_split=split if split in {"train", "val", "test"} else None,
            meta={"subtype": "bacteria" if "bacteria" in path.stem.lower()
                  else "virus" if "virus" in path.stem.lower() else None},
        ))
    return records


# ----- dataset -----

class ChestRadiographDataset(Dataset):
    """Loads a radiograph, computes its quality features, applies CLAHE and letterbox resizing.

    With `cache_dir`, the preprocessed image and its quality features are stored once as .npz files.
    """

    def __init__(self, records: list[ImageRecord], cfg: ImageConfig, train: bool = False,
                 augment: ImageAugment | None = None, cache_dir: str | Path | None = None, seed: int = 0) -> None:
        self.records = records
        self.cfg = cfg
        self.train = train
        self.augment = augment
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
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

    def _cache_path(self, record: ImageRecord) -> Path:
        key = f"{record.path}|{self.cfg.image_size}|{self.cfg.clahe_clip_limit}|{self.cfg.clahe_tile_grid}"
        return self.cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.npz"

    def load(self, record: ImageRecord) -> tuple[np.ndarray, np.ndarray]:
        cache = self._cache_path(record) if self.cache_dir else None
        if cache is not None and cache.exists():
            with np.load(cache) as stored:
                return stored["image"], stored["quality"]
        gray = load_grayscale(record.path)
        quality = image_quality_features(gray)
        image = preprocess_radiograph(gray, self.cfg.image_size, self.cfg.clahe_clip_limit, self.cfg.clahe_tile_grid)
        if cache is not None:
            np.savez(cache, image=image, quality=quality)
        return image, quality

    def __getitem__(self, i: int) -> dict:
        record = self.records[i]
        image, quality = self.load(record)
        tensor = to_tensor(image)
        if self.cfg.in_channels > 1:
            tensor = tensor.expand(self.cfg.in_channels, -1, -1).clone()
        if self.train and self.augment is not None:
            tensor = self.augment(tensor, self._random.get())
        return {
            "image": tensor,
            "label": record.label,
            "quality": torch.from_numpy(np.asarray(quality, dtype=np.float32)),
            "patient_id": record.patient_id,
            "source": record.source,
        }


class FindingsRadiographDataset(ChestRadiographDataset):
    """ChestX-ray14 images with the 14-finding multi-label target, for the teacher's pre-training."""

    def __getitem__(self, i: int) -> dict:
        item = super().__getitem__(i)
        item["findings"] = torch.from_numpy(findings_vector(self.records[i].meta["findings"]))
        return item
