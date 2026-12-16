"""PyTorch dataset over the manifest. Requires PyTorch."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step1_input.input import load_gray  # noqa: E402
from step3_preprocess.preprocess import preprocess  # noqa: E402
from train.augment import augment_gray  # noqa: E402


def is_macos_junk(path: str) -> bool:
    """macOS adds __MACOSX folders and ._ files to zip archives. They are not X-rays."""
    return "__MACOSX" in Path(path).parts or os.path.basename(path).startswith("._")


class ChestXrayDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, keep_classes=(0, 1, 2, 3),
                 image_size: int = 224, clahe_clip: float = 2.0, augment: bool = False):
        df = manifest[(manifest["split"] == split) & (manifest["label"].isin(keep_classes))]
        df = df[~df["path"].map(is_macos_junk)]
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.clahe_clip = clahe_clip
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = load_gray(row["path"])
        if self.augment:
            img = augment_gray(img, np.random.default_rng())
        x = preprocess(img, self.image_size, self.clahe_clip)
        return torch.from_numpy(x), int(row["label"])


NIH_FINDINGS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
                "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
                "Pleural_Thickening", "Hernia"]


def findings_vector(finding_labels: str) -> np.ndarray:
    """'Effusion|Mass' -> 14-long 0/1 vector. 'No Finding' is all zeros."""
    present = {p.strip() for p in str(finding_labels).split("|")}
    return np.array([1.0 if f in present else 0.0 for f in NIH_FINDINGS], dtype=np.float32)


class FindingsDataset(Dataset):
    """ChestX-ray14 images with their 14-finding multi-label target (for teacher pre-training).

    Takes the rows of the manifest it is given (use only dataset == chestxray14 rows from the
    train or val split, so the patient-level split is respected).
    """

    def __init__(self, df: pd.DataFrame, image_size: int = 224, clahe_clip: float = 2.0,
                 augment: bool = False):
        df = df[~df["path"].map(is_macos_junk)]
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.clahe_clip = clahe_clip
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = load_gray(row["path"])
        if self.augment:
            img = augment_gray(img, np.random.default_rng())
        x = preprocess(img, self.image_size, self.clahe_clip)
        return torch.from_numpy(x), torch.from_numpy(findings_vector(row["source_label"]))
