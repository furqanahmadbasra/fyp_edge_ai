"""SincNet front end (Ravanelli and Bengio, 2018): band-pass filters with learnable cut-off frequencies."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class SincConv1d(nn.Module):
    """Each filter has two parameters (low cut-off and bandwidth), so the layer is kept at FP16."""

    precision = "fp16"

    def __init__(self, out_channels: int = 80, kernel_size: int = 251, sample_rate: int = 16000,
                 stride: int = 10, min_low_hz: float = 50.0, min_band_hz: float = 50.0) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.stride = stride
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        low_hz = 30.0
        high_hz = sample_rate / 2 - (min_low_hz + min_band_hz)
        hz = _mel_to_hz(np.linspace(_hz_to_mel(low_hz), _hz_to_mel(high_hz), out_channels + 1))
        self.low_hz_ = nn.Parameter(torch.tensor(hz[:-1], dtype=torch.float32).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.tensor(np.diff(hz), dtype=torch.float32).view(-1, 1))

        half = kernel_size // 2
        n_lin = torch.linspace(0, kernel_size / 2 - 1, steps=half)
        self.register_buffer("window", 0.54 - 0.46 * torch.cos(2 * math.pi * n_lin / kernel_size), persistent=False)
        n = (kernel_size - 1) / 2.0
        self.register_buffer("n", 2 * math.pi * torch.arange(-n, 0).view(1, -1) / sample_rate, persistent=False)

    def filters(self) -> torch.Tensor:
        low = self.min_low_hz + self.low_hz_.abs()
        high = torch.clamp(low + self.min_band_hz + self.band_hz_.abs(), self.min_low_hz, self.sample_rate / 2)
        band = (high - low)[:, 0]
        left = (torch.sin(high @ self.n) - torch.sin(low @ self.n)) / (self.n / 2) * self.window
        center = 2 * band.view(-1, 1)
        kernel = torch.cat([left, center, torch.flip(left, dims=[1])], dim=1) / (2 * band[:, None])
        return kernel.view(self.out_channels, 1, self.kernel_size)

    def cutoffs_hz(self) -> torch.Tensor:
        low = self.min_low_hz + self.low_hz_.abs()
        high = torch.clamp(low + self.min_band_hz + self.band_hz_.abs(), self.min_low_hz, self.sample_rate / 2)
        return torch.cat([low, high], dim=1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform [B, 1, S] -> [B, out_channels, ceil(S / stride)]."""
        return F.conv1d(waveform, self.filters().to(waveform.dtype), stride=self.stride, padding=self.kernel_size // 2)
