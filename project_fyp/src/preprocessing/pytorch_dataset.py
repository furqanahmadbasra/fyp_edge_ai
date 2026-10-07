import os
import torch
import pandas as pd
import torchaudio
from torch.utils.data import Dataset
from pathlib import Path

class ICBHIDataset(Dataset):
    """
    Subtask 10: PyTorch Dataset Implementation
    Loads final processed chunks, applies training-time augmentation, and returns
    tensors ready for the SincNet encoder.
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
        filepath = self.data_dir / self.split / row["filename"]
        
        # Load audio tensor. It is already 16kHz and exactly [1, 80000]
        waveform, sr = torchaudio.load(filepath)
        
        valid_samples = row["valid_samples"]
        label = row["label"]
        
        # Training-Time Balancing: Light Audio Augmentation
        if self.augment and self.split == "train":
            waveform = self._apply_augmentation(waveform, valid_samples)
            
        return waveform, valid_samples, label
        
    def _apply_augmentation(self, waveform, valid_samples):
        """
        Light audio augmentation (Gaussian noise).
        Applied ONLY to the valid portions of the audio to preserve the pure zero-padding.
        """
        # Generate small Gaussian noise
        noise = torch.randn_like(waveform) * 0.005
        
        # Only add noise to the actual real samples, leaving padding as absolute zeros
        waveform[0, :valid_samples] += noise[0, :valid_samples]
        
        # Re-clip to ensure the physics of the wave stay within [-3.0, 3.0] bounds
        waveform = torch.clamp(waveform, min=-3.0, max=3.0)
        
        return waveform
