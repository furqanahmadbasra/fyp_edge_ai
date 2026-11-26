import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SincConv1d(nn.Module):
    """Learnable sinc band-pass filters, initialized with Mel-spaced bands."""

    def __init__(
        self,
        out_channels: int = 80,
        kernel_size: int = 251,
        stride: int = 10,
        sample_rate: int = 16000,
        min_low_hz: float = 80.0,
        min_band_hz: float = 20.0,
        max_high_hz: float | None = 2200.0,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd for a centered Sinc filter.")
        if sample_rate <= 0 or out_channels <= 0:
            raise ValueError("sample_rate and out_channels must be positive.")

        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.sample_rate = float(sample_rate)
        self.min_low_hz = float(min_low_hz)
        self.min_band_hz = float(min_band_hz)
        nyquist = self.sample_rate / 2.0
        self.max_hz = float(min(nyquist, max_high_hz)) if max_high_hz is not None else nyquist

        if self.min_low_hz + self.min_band_hz >= self.max_hz:
            raise ValueError("Frequency constraints leave no valid filter range.")

        # Mel-spaced initial band edges. Use 2 intervals per filter for overlap.
        mel_min = 2595.0 * math.log10(1.0 + self.min_low_hz / 700.0)
        mel_max = 2595.0 * math.log10(1.0 + (self.max_hz - 1.0) / 700.0)
        mel_edges = torch.linspace(mel_min, mel_max, out_channels + 2)
        hz_edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
        low_init = hz_edges[:-2]
        high_init = hz_edges[2:].clamp(max=self.max_hz - 1.0)
        width_init = (high_init - low_init).clamp(min=self.min_band_hz + 1e-2)

        # Parameterization guarantees valid cutoffs during optimization.
        low_room = self.max_hz - self.min_low_hz - self.min_band_hz
        low_fraction = ((low_init - self.min_low_hz) / low_room).clamp(1e-4, 1.0 - 1e-4)
        band_room = (self.max_hz - low_init - self.min_band_hz).clamp_min(1e-3)
        band_fraction = ((width_init - self.min_band_hz) / band_room).clamp(1e-4, 1.0 - 1e-4)
        self.low_raw = nn.Parameter(torch.logit(low_fraction))
        self.band_raw = nn.Parameter(torch.logit(band_fraction))

        n = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        self.register_buffer("time_index", n)
        window = 0.54 + 0.46 * torch.cos(2.0 * math.pi * n / (kernel_size - 1))
        self.register_buffer("window", window)

    def cutoff_frequencies(self):
        low_room = self.max_hz - self.min_low_hz - self.min_band_hz
        low = self.min_low_hz + torch.sigmoid(self.low_raw) * low_room
        band_room = (self.max_hz - low - self.min_band_hz).clamp_min(1e-3)
        bandwidth = self.min_band_hz + torch.sigmoid(self.band_raw) * band_room
        high = low + bandwidth
        return low, high

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [batch, 1, time]
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError(f"Expected [B,1,T], got {tuple(waveform.shape)}")
        low, high = self.cutoff_frequencies()
        t = self.time_index.to(device=waveform.device, dtype=waveform.dtype)
        window = self.window.to(device=waveform.device, dtype=waveform.dtype)

        # Ideal low-pass impulse response difference -> band-pass filter.
        low_norm = (low / self.sample_rate).to(dtype=waveform.dtype)[:, None]
        high_norm = (high / self.sample_rate).to(dtype=waveform.dtype)[:, None]
        lp_high = 2.0 * high_norm * torch.sinc(2.0 * high_norm * t[None, :])
        lp_low = 2.0 * low_norm * torch.sinc(2.0 * low_norm * t[None, :])
        filters = ((lp_high - lp_low) * window[None, :]).unsqueeze(1)
        return F.conv1d(waveform, filters, stride=self.stride, padding=0)
