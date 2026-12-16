"""PyTorch dataset over the manifest. Requires PyTorch."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step1_input.input import load_gray  # noqa: E402
from step3_preprocess.preprocess import preprocess  # noqa: E402


def is_macos_junk(path: str) -> bool:
    """macOS adds __MACOSX folders and ._ files to zip archives. They are not X-rays."""
    return "__MACOSX" in Path(path).parts or os.path.basename(path).startswith("._")


class ChestXrayDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, keep_classes=(0, 1, 2),
                 image_size: int = 224, clahe_clip: float = 2.0):
        df = manifest[(manifest["split"] == split) & (manifest["label"].isin(keep_classes))]
        df = df[~df["path"].map(is_macos_junk)]
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.clahe_clip = clahe_clip

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        x = preprocess(load_gray(row["path"]), self.image_size, self.clahe_clip)
        return torch.from_numpy(x), int(row["label"])
