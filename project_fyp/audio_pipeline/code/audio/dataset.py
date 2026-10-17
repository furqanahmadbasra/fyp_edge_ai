import os
import random
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from audio.metrics import patient_balanced_chunk_weights


def source_recording_id_from_filename(filename: str) -> str:
    """Remove generated channel/chunk suffixes while retaining source-recording fields."""
    return re.sub(r"_ch\d+_chunk\d+\.wav$", "", filename)


def shift_audio_without_wrap(waveform: torch.Tensor, valid_samples: int, shift: int):
    """Shift only the valid prefix, filling exposed samples with silence."""
    if abs(shift) >= valid_samples:
        raise ValueError("shift magnitude must be smaller than valid_samples.")
    valid_audio = waveform[..., :valid_samples]
    if shift > 0:
        valid_audio = torch.nn.functional.pad(valid_audio, (shift, 0))[..., :valid_samples]
    elif shift < 0:
        valid_audio = torch.nn.functional.pad(valid_audio, (0, -shift))[
            ..., -shift:valid_samples - shift
        ]
    waveform[..., :valid_samples] = valid_audio
    waveform[..., valid_samples:] = 0
    return waveform


class AudioChunkDataset(Dataset):
    def __init__(
        self,
        metadata_path,
        data_dir,
        split="train",
        target_sr=16000,
        target_samples=80000,
        noise_probability=0.5,
        gain_probability=0.5,
        shift_probability=0.3,
        max_shift_samples=4000,
        freq_mask_probability=0.3,
        freq_mask_max_ratio=0.08,
    ):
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
        self.noise_probability = noise_probability
        self.gain_probability = gain_probability
        self.shift_probability = shift_probability
        self.max_shift_samples = max_shift_samples
        self.freq_mask_probability = freq_mask_probability
        self.freq_mask_max_ratio = freq_mask_max_ratio
        for name, probability in (
            ("noise_probability", noise_probability),
            ("gain_probability", gain_probability),
            ("shift_probability", shift_probability),
            ("freq_mask_probability", freq_mask_probability),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        if not 0.0 <= freq_mask_max_ratio <= 1.0:
            raise ValueError("freq_mask_max_ratio must be in [0, 1].")
        if max_shift_samples < 0:
            raise ValueError("max_shift_samples must be non-negative.")
        if target_sr <= 0 or target_samples <= 0:
            raise ValueError("target_sr and target_samples must be positive.")
        
        self.metadata = pd.read_csv(metadata_path)
        required_columns = {
            "filename", "patient_id", "recording_id", "channel_id",
            "label", "split", "chunk_id", "valid_samples",
        }
        missing_columns = required_columns.difference(self.metadata.columns)
        if missing_columns:
            raise ValueError(
                f"Metadata is missing required columns: {sorted(missing_columns)}"
            )
        
        # Filter by split
        self.metadata = self.metadata[self.metadata["split"] == split].reset_index(drop=True)
        if self.metadata.empty:
            raise ValueError(f"No data found for split '{split}' in {metadata_path}.")

        self.metadata["patient_id"] = self.metadata["patient_id"].astype(str)
        self.metadata["label"] = self.metadata["label"].astype(int)
        if "source_recording_id" not in self.metadata:
            self.metadata["source_recording_id"] = self.metadata["filename"].map(
                source_recording_id_from_filename
            )
        if self.metadata["source_recording_id"].isna().any():
            raise ValueError("Metadata contains rows without a source recording ID.")

        if self.split == "train":
            self.metadata["loss_weight"] = patient_balanced_chunk_weights(
                self.metadata
            )
        else:
            self.metadata["loss_weight"] = 1.0

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        
        # Build file path based on split and filename
        # Structure: data_processed/{split}/{filename}
        file_path = os.path.join(self.data_dir, self.split, row['filename'])
        
        import soundfile as sf
        try:
            data, sample_rate = sf.read(file_path, dtype="float32")
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Error loading {file_path}: {exc}") from exc
        waveform = torch.from_numpy(data)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.t()
        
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
        if not 1 <= valid_samples <= self.target_samples:
            raise ValueError(
                f"valid_samples must be in [1, {self.target_samples}] for {file_path}, "
                f"got {valid_samples}"
            )
        waveform[..., valid_samples:] = 0
        
        # --- On-the-fly Data Augmentation (Training Only) ---
        if self.split == "train":
            valid_audio = waveform[..., :valid_samples]
            if random.random() < self.noise_probability:
                valid_audio = valid_audio + torch.randn_like(valid_audio) * 0.005
            if random.random() < self.gain_probability:
                gain = random.uniform(0.8, 1.2)
                valid_audio = valid_audio * gain
            if self.max_shift_samples and random.random() < self.shift_probability:
                max_shift = min(self.max_shift_samples, valid_samples - 1)
                shift = random.randint(-max_shift, max_shift)
                waveform = shift_audio_without_wrap(waveform, valid_samples, shift)
                valid_audio = waveform[..., :valid_samples]
            if self.freq_mask_probability > 0 and random.random() < self.freq_mask_probability:
                valid_len = valid_audio.shape[-1]
                if valid_len > 100:
                    spec = torch.fft.rfft(valid_audio, dim=-1)
                    num_bins = spec.shape[-1]
                    max_bins = max(1, int(num_bins * self.freq_mask_max_ratio))
                    mask_width = random.randint(1, max_bins)
                    f0 = random.randint(0, num_bins - mask_width)
                    spec[..., f0 : f0 + mask_width] = 0
                    valid_audio = torch.fft.irfft(spec, n=valid_len, dim=-1)
            waveform[..., :valid_samples] = valid_audio.clamp(-3.0, 3.0)
            waveform[..., valid_samples:] = 0
        
        return {
            "waveform": waveform,
            "valid_samples": valid_samples,
            "label": label,
            "loss_weight": float(row["loss_weight"]),
            "patient_id": row['patient_id'],
            "recording_id": row['recording_id'],
            "source_recording_id": row["source_recording_id"],
            "channel_id": row['channel_id'],
            "chunk_id": row['chunk_id']
        }

def get_dataloader(
    metadata_path,
    data_dir,
    split="train",
    batch_size=16,
    shuffle=True,
    num_workers=4,
    balanced_sampler=False,
    **dataset_options,
):
    dataset = AudioChunkDataset(
        metadata_path, data_dir, split=split, **dataset_options
    )
    sampler = None
    if split == "train" and balanced_sampler:
        weights = dataset.metadata["loss_weight"].to_numpy(dtype=np.float64)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
        )
        shuffle = False

    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
