import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import soundfile as sf
from torch.utils.data import Dataset
from pathlib import Path

class CombinedRespiratoryDataset(Dataset):
    """
    Unified PyTorch Dataset for Multi-Dataset Respiratory Audio (ICBHI, KAUH, BRACETS).
    - Standardized 16 kHz 5-second chunks (80,000 samples) by default.
    - Supports on-the-fly downsampling to 4 kHz (20,000 samples) for 1D models (SincNet).
    - Zero patient leakage across Train, Validation, and Test partitions.
    - Uses soundfile for robust cross-platform loading without FFmpeg DLL dependencies.
    """
    def __init__(self, metadata_csv, data_dir, split="train", target_sr=16000, augment=False):
        self.data_dir = Path(data_dir)
        self.split = split
        self.target_sr = target_sr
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
        
        # Load audio using soundfile
        data, sr = sf.read(filepath, dtype="float32")
        waveform = torch.from_numpy(data).unsqueeze(0)  # Shape: [1, 80000]
        
        valid_samples = int(row["valid_samples"])
        label = int(row["label"])
        
        # Training-Time Data Augmentation (Gaussian Noise)
        if self.augment and self.split == "train":
            waveform = self._apply_augmentation(waveform)
            
        # Optional On-the-Fly Downsampling for 1D SincNet (16 kHz -> 4 kHz: 80,000 -> 20,000 samples)
        if self.target_sr == 4000:
            waveform = F.interpolate(waveform.unsqueeze(0), size=20000, mode="linear", align_corners=False).squeeze(0)
            valid_samples = int(valid_samples * (4000 / 16000))
            
        return waveform, valid_samples, label
        
    def _apply_augmentation(self, waveform):
        """
        Light audio augmentation (Gaussian noise) to enhance model generalization.
        """
        noise = torch.randn_like(waveform) * 0.005
        waveform = torch.clamp(waveform + noise, min=-3.0, max=3.0)
        return waveform

def compute_class_weights(metadata_csv, split="train", num_classes=4):
    """
    Computes balanced class weights inversely proportional to class frequencies:
        weight_c = N_total / (num_classes * N_c)
    Returns:
        torch.FloatTensor of shape [num_classes] to pass to CrossEntropyLoss or FocalLoss.
    """
    df = pd.read_csv(metadata_csv)
    if split is not None:
        df = df[df["split"] == split]
        
    total_samples = len(df)
    counts = df["label"].value_counts().to_dict()
    
    weights = []
    for c in range(num_classes):
        n_c = counts.get(c, 0)
        if n_c > 0:
            w = total_samples / (num_classes * n_c)
        else:
            w = 1.0
        weights.append(w)
        
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    # Normalize weights so mean is 1.0
    weights_tensor = weights_tensor / weights_tensor.mean()
    return weights_tensor
