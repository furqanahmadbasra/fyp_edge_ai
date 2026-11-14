import os
import torch
import pandas as pd
import soundfile as sf
from torch.utils.data import Dataset
from pathlib import Path

class CombinedRespiratoryDataset(Dataset):
    """
    Unified PyTorch Dataset for Multi-Dataset Respiratory Audio.
    Loads standardized 16 kHz 5-second chunks (80,000 samples) across
    ICBHI, KAUH, and TR datasets with zero patient leakage.
    Uses soundfile for robust cross-platform loading without FFmpeg DLL dependencies.
    """
    def __init__(self, metadata_csv, data_dir, split="train", augment=False):
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment
        
        # Load metadata and filter exclusively by the requested split
        full_metadata = pd.read_csv(metadata_csv)
        self.metadata = full_metadata[full_metadata["split"] == split].reset_index(drop=True)
        
    def __len__(self):
        return len(self.metadata)
        
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        
        # Build path to the processed audio file
        filepath = str(self.data_dir / self.split / row["filename"])
        
        # Load audio using soundfile (cross-platform, zero C++ codec dependency)
        data, sr = sf.read(filepath, dtype="float32")
        waveform = torch.from_numpy(data).unsqueeze(0)  # Shape: [1, 80000]
        
        valid_samples = int(row["valid_samples"])
        label = int(row["label"])
        
        # Training-Time Balancing: Light Audio Augmentation
        if self.augment and self.split == "train":
            waveform = self._apply_augmentation(waveform, valid_samples)
            
        return waveform, valid_samples, label
        
    def _apply_augmentation(self, waveform, valid_samples):
        """
        Light audio augmentation (Gaussian noise).
        Applied ONLY to the valid portions of the audio to preserve pure zero-padding.
        """
        noise = torch.randn_like(waveform) * 0.005
        waveform[0, :valid_samples] += noise[0, :valid_samples]
        waveform = torch.clamp(waveform, min=-3.0, max=3.0)
        return waveform
