import os
import random
import re
import numpy as np
import pandas as pd
import torch
import torchaudio.functional as F_audio
from scipy.signal import butter, sosfiltfilt, sosfilt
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


def apply_highpass_filter(
    waveform: torch.Tensor,
    valid_samples: int,
    cutoff_hz: float = 100.0,
    sample_rate: int = 16000,
    order: int = 5,
) -> torch.Tensor:
    """
    Applies a zero-phase Butterworth high-pass filter to the valid audio prefix.
    Strips sub-100Hz hardware rumble, body movement, and heartbeat artifacts.
    Preserves trailing zero-padding in [valid_samples:].
    """
    if cutoff_hz <= 0.0 or cutoff_hz >= sample_rate / 2.0:
        return waveform
    if valid_samples <= 0:
        return waveform

    valid_np = waveform[..., :valid_samples].numpy()
    sos = butter(order, cutoff_hz, btype="high", fs=sample_rate, output="sos")
    padlen = 3 * (2 * order + 1)
    if valid_np.shape[-1] > padlen:
        filtered_np = sosfiltfilt(sos, valid_np, axis=-1).astype(np.float32)
    else:
        filtered_np = sosfilt(sos, valid_np, axis=-1).astype(np.float32)

    waveform[..., :valid_samples] = torch.from_numpy(np.ascontiguousarray(filtered_np))
    waveform[..., valid_samples:] = 0.0
    return waveform


def apply_pneumonia_augmentations(
    waveform: torch.Tensor,
    valid_samples: int,
    sample_rate: int = 16000,
    target_samples: int = 80000,
    time_stretch_prob: float = 0.4,
    time_stretch_range: tuple = (0.9, 1.1),
    pitch_shift_prob: float = 0.4,
    pitch_shift_range: tuple = (-1.0, 1.0),
) -> tuple:
    """
    Applies minority-targeted acoustic variation (speed/time-stretch & pitch-shift)
    specifically to Pneumonia chunks to prevent overfitting to the small patient cohort.
    """
    # 1. Pitch shift (preserves duration)
    if pitch_shift_prob > 0.0 and random.random() < pitch_shift_prob:
        n_steps = random.uniform(pitch_shift_range[0], pitch_shift_range[1])
        valid_audio = waveform[..., :valid_samples]
        shifted = F_audio.pitch_shift(valid_audio, sample_rate=sample_rate, n_steps=n_steps)
        waveform[..., :valid_samples] = shifted

    # 2. Speed / Time stretch (resampling)
    if time_stretch_prob > 0.0 and random.random() < time_stretch_prob:
        rate = random.uniform(time_stretch_range[0], time_stretch_range[1])
        valid_audio = waveform[..., :valid_samples]
        stretched = F_audio.resample(valid_audio, orig_freq=sample_rate, new_freq=int(sample_rate * rate))
        new_len = min(stretched.shape[-1], target_samples)
        new_waveform = torch.zeros_like(waveform)
        new_waveform[..., :new_len] = stretched[..., :new_len]
        waveform = new_waveform
        valid_samples = new_len

    return waveform, valid_samples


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
        highpass_cutoff_hz=100.0,
        pneumonia_label=2,
        pneumonia_time_stretch_probability=0.4,
        pneumonia_pitch_shift_probability=0.4,
        num_classes=3,
    ):
        """
        Initializes the AudioChunkDataset.

        Args:
            metadata_path (str): Path to the metadata.csv file.
            data_dir (str): Root directory where audio chunks are stored (e.g., data_processed/train).
            split (str): The dataset split to load ("train", "validation", "test").
            target_sr (int): Target sampling rate (default 16000).
            target_samples (int): Target number of samples per chunk (default 80000).
            highpass_cutoff_hz (float): Cutoff frequency for highpass filter (default 100.0 Hz).
            pneumonia_label (int): Integer label representing Pneumonia (default 2).
            pneumonia_time_stretch_probability (float): Probability of time-stretching Pneumonia chunks.
            pneumonia_pitch_shift_probability (float): Probability of pitch-shifting Pneumonia chunks.
        """
        self.data_dir = data_dir
        self.target_sr = target_sr
        self.target_samples = target_samples
        self.split = split
        self.noise_probability = noise_probability
        self.gain_probability = gain_probability
        self.shift_probability = shift_probability
        self.max_shift_samples = max_shift_samples
        self.highpass_cutoff_hz = float(highpass_cutoff_hz) if highpass_cutoff_hz is not None else 0.0
        self.pneumonia_label = int(pneumonia_label) if pneumonia_label is not None else 2
        self.pneumonia_time_stretch_probability = float(pneumonia_time_stretch_probability)
        self.pneumonia_pitch_shift_probability = float(pneumonia_pitch_shift_probability)

        for name, probability in (
            ("noise_probability", noise_probability),
            ("gain_probability", gain_probability),
            ("shift_probability", shift_probability),
            ("pneumonia_time_stretch_probability", self.pneumonia_time_stretch_probability),
            ("pneumonia_pitch_shift_probability", self.pneumonia_pitch_shift_probability),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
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

        # Filter out classes outside the configured class range (e.g. discard "Others" when num_classes=3)
        if num_classes is not None:
            self.metadata = self.metadata[self.metadata["label"].isin(range(num_classes))].reset_index(drop=True)
            if self.metadata.empty:
                raise ValueError(f"No data found for classes 0 to {num_classes-1} in split '{split}'.")

        self.num_classes = num_classes

        if "source_recording_id" not in self.metadata:
            self.metadata["source_recording_id"] = self.metadata["filename"].map(
                source_recording_id_from_filename
            )
        if self.metadata["source_recording_id"].isna().any():
            raise ValueError("Metadata contains rows without a source recording ID.")

        if self.split == "train":
            self.metadata["loss_weight"] = patient_balanced_chunk_weights(
                self.metadata, num_classes=self.num_classes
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
        
        # --- High-Pass Filtering (Applied across all splits to strip <100Hz rumble) ---
        if self.highpass_cutoff_hz > 0:
            waveform = apply_highpass_filter(
                waveform,
                valid_samples=valid_samples,
                cutoff_hz=self.highpass_cutoff_hz,
                sample_rate=self.target_sr,
            )

        # --- On-the-fly Data Augmentation (Training Only) ---
        if self.split == "train":
            # Targeted minority augmentation for Pneumonia
            if label == self.pneumonia_label:
                waveform, valid_samples = apply_pneumonia_augmentations(
                    waveform,
                    valid_samples=valid_samples,
                    sample_rate=self.target_sr,
                    target_samples=self.target_samples,
                    time_stretch_prob=self.pneumonia_time_stretch_probability,
                    pitch_shift_prob=self.pneumonia_pitch_shift_probability,
                )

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
