import os
import random
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader

class AudioChunkDataset(Dataset):
    def __init__(self, metadata_path, data_dir, split="train", target_sr=16000, target_samples=80000):
        """
        Initializes the AudioChunkDataset.

        Args:
            metadata_path (str): Path to the metadata.csv file.
            data_dir (str): Root directory where audio chunks are stored (e.g., data_processed/train).
            split (str): The dataset split to load ("train", "validation", "test").
            target_sr (int): Target sampling rate (default 16000).
            target_samples (int): Target number of samples per chunk (default 80000).
        """
        self.data_dir = data_dir
        self.target_sr = target_sr
        self.target_samples = target_samples
        self.split = split
        
        # Read metadata (no header in the CSV)
        column_names = [
            "filename", "patient_id", "recording_id", "channel_id", 
            "label", "split", "chunk_id", "valid_samples"
        ]
        self.metadata = pd.read_csv(metadata_path, names=column_names, header=0)
        
        # Filter by split
        self.metadata = self.metadata[self.metadata["split"] == split].reset_index(drop=True)
        
        if len(self.metadata) == 0:
            print(f"Warning: No data found for split '{split}'.")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        
        # Build file path based on split and filename
        # Structure: data_processed/{split}/{filename}
        file_path = os.path.join(self.data_dir, self.split, row['filename'])
        
        # Load audio using soundfile directly to bypass torchaudio/torchcodec completely
        try:
            import soundfile as sf
            data, sample_rate = sf.read(file_path, dtype='float32')
            waveform = torch.from_numpy(data)
            # soundfile returns [time, channels], torchaudio expects [channels, time]
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            else:
                waveform = waveform.t()
        except Exception as e:
            raise RuntimeError(f"Error loading {file_path}: {e}")
        
        # Verify precision and channels
        if waveform.dtype != torch.float32:
            waveform = waveform.to(torch.float32)
        
        if waveform.shape[0] != 1:
            raise ValueError(f"Expected 1 channel, but got {waveform.shape[0]} in {file_path}")
            
        if sample_rate != self.target_sr:
            raise ValueError(f"Expected sample rate {self.target_sr}, but got {sample_rate} in {file_path}")
            
        if waveform.shape[1] != self.target_samples:
            raise ValueError(f"Expected {self.target_samples} samples, but got {waveform.shape[1]} in {file_path}")
            
        # Ensure NaN / inf checks
        if torch.isnan(waveform).any() or torch.isinf(waveform).any():
            raise ValueError(f"Corrupted waveform (NaN/Inf) found in {file_path}")
            
        valid_samples = int(row['valid_samples'])
        label = int(row['label'])
        
        # --- On-the-fly Data Augmentation (Training Only) ---
        if self.split == "train":
            # 1. Add Gaussian noise (50% chance, mild SNR)
            if random.random() < 0.5:
                noise = torch.randn_like(waveform) * 0.005
                waveform = waveform + noise
            # 2. Random volume scaling ±20% (50% chance)
            if random.random() < 0.5:
                gain = random.uniform(0.8, 1.2)
                waveform = waveform * gain
            # 3. Random time shift ±0.25s = ±4000 samples (30% chance)
            if random.random() < 0.3:
                shift = random.randint(-4000, 4000)
                waveform = torch.roll(waveform, shifts=shift, dims=-1)
        
        return {
            "waveform": waveform,
            "valid_samples": valid_samples,
            "label": label,
            "patient_id": row['patient_id'],
            "recording_id": row['recording_id'],
            "channel_id": row['channel_id'],
            "chunk_id": row['chunk_id']
        }

def get_dataloader(metadata_path, data_dir, split="train", batch_size=16, shuffle=True, num_workers=4):
    dataset = AudioChunkDataset(metadata_path, data_dir, split=split)
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
