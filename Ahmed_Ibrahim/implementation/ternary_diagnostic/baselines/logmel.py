"""Log-Mel spectrogram front end (pure PyTorch) with a ResNet-18 classifier, the spectrogram baseline."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import NUM_CLASSES


def hz_to_mel(f: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def mel_to_hz(m: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_fft: int, n_mels: int, sample_rate: int, f_min: float = 50.0,
                   f_max: float | None = None) -> torch.Tensor:
    """Triangular HTK-style filters [n_mels, n_fft // 2 + 1], each normalised to unit area."""
    f_max = f_max or sample_rate / 2
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(torch.linspace(hz_to_mel(torch.tensor(f_min)), hz_to_mel(torch.tensor(f_max)), n_mels + 2))
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - lower) / (centre - lower)
    falling = (upper - freqs) / (upper - centre)
    filters = torch.clamp(torch.minimum(rising, falling), min=0.0)
    return filters * (2.0 / (upper - lower))


class LogMelSpectrogram(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_fft: int = 1024, win_ms: float = 25.0, hop_ms: float = 10.0,
                 n_mels: int = 128, f_min: float = 50.0) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win = int(sample_rate * win_ms / 1000)
        self.hop = int(sample_rate * hop_ms / 1000)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        self.register_buffer("filters", mel_filterbank(n_fft, n_mels, sample_rate, f_min), persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """[B, S] -> normalised log-Mel image [B, 1, n_mels, frames]."""
        spec = torch.stft(waveform.float(), self.n_fft, self.hop, self.win, self.window, return_complex=True).abs() ** 2
        mel = torch.log(torch.matmul(self.filters, spec) + 1e-6)
        mean = mel.mean(dim=(1, 2), keepdim=True)
        std = mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        return ((mel - mean) / std).unsqueeze(1)


def _single_channel_resnet18(num_classes: int, pretrained: bool) -> nn.Module:
    try:
        import torchvision
    except ImportError as exc:
        raise ImportError("the spectrogram and CNN baselines need torchvision (see requirements.txt)") from exc
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    conv = model.conv1
    model.conv1 = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    if pretrained:
        with torch.no_grad():
            model.conv1.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class LogMelResNet(nn.Module):
    """Spectrogram baseline. `pretrained=True` downloads ImageNet weights and is off by default."""

    def __init__(self, sample_rate: int = 16000, num_classes: int = NUM_CLASSES, pretrained: bool = False) -> None:
        super().__init__()
        self.frontend = LogMelSpectrogram(sample_rate)
        self.backbone = _single_channel_resnet18(num_classes, pretrained)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.frontend(waveform))
