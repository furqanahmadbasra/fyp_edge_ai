"""FP32 SincNet + residual 1D-CNN + official Mamba-3 MIMO starter.

Expected input: waveform [B, 1, 80000], 16 kHz, 5-second chunks.
This is a starter scaffold. Run the CUDA/Mamba smoke test before training.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba3


class SincConv1d(nn.Module):
    """Learnable sinc band-pass filters, initialized with Mel-spaced bands."""

    def __init__(
        self,
        out_channels: int = 80,
        kernel_size: int = 251,
        stride: int = 10,
        sample_rate: int = 16000,
        min_low_hz: float = 30.0,
        min_band_hz: float = 20.0,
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
        self.max_hz = self.sample_rate / 2.0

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


class ResidualConvBlock(nn.Module):
    """One stride-2 Conv1d main path plus a matching 1x1 residual path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5,
                 stride: int = 2, negative_slope: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1,
                      stride=stride, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.bn(self.conv(x))
        skip = self.shortcut(x)
        return F.leaky_relu(main + skip, negative_slope=self.negative_slope)


def downsample_mask(mask: torch.Tensor, kernel_size: int, stride: int,
                    padding: int = 0) -> torch.Tensor:
    """Propagate fractional validity through a temporal receptive field.

    mask is [B, L] with 1 for real samples/tokens and 0 for padding.
    Returned values are proportions in [0,1]; pooling uses them as weights.
    """
    mask = mask.unsqueeze(1).float()
    return F.avg_pool1d(mask, kernel_size=kernel_size, stride=stride,
                        padding=padding, count_include_pad=False).squeeze(1)


class Mamba3ResidualBlock(nn.Module):
    """Residual wrapper around the official Mamba3 mixer in MIMO mode."""

    def __init__(self, d_model: int = 256, d_state: int = 16, expand: int = 2,
                 headdim: int = 64, mimo_rank: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if 32 % mimo_rank != 0:
            raise ValueError("For the FP32 starter, choose mimo_rank dividing 32.")
        self.norm = nn.RMSNorm(d_model)
        self.mixer = Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            is_mimo=True,
            mimo_rank=mimo_rank,
            # Official README guidance: 32 / rank for non-BF16 inputs.
            chunk_size=32 // mimo_rank,
            is_outproj_norm=False,
            dtype=torch.float32,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mixer(self.norm(x)))


class AudioEncoder(nn.Module):
    """5-sec waveform -> 256-D chunk embedding, all in FP32."""

    def __init__(self, num_mamba_blocks: int = 4, mimo_rank: int = 4) -> None:
        super().__init__()
        self.sinc = SincConv1d(out_channels=80, kernel_size=251, stride=10,
                               sample_rate=16000)
        self.sinc_bn = nn.BatchNorm1d(80)
        self.cnn1 = ResidualConvBlock(80, 96, kernel_size=5, stride=2)
        self.cnn2 = ResidualConvBlock(96, 128, kernel_size=5, stride=2)
        self.cnn3 = ResidualConvBlock(128, 192, kernel_size=5, stride=2)
        self.feature_proj = nn.Linear(192, 256)
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(d_model=256, d_state=16, expand=2,
                                headdim=64, mimo_rank=mimo_rank)
            for _ in range(num_mamba_blocks)
        ])

    def forward(self, waveform: torch.Tensor,
                valid_samples: torch.Tensor | None = None,
                return_shapes: bool = False):
        if waveform.ndim != 3 or waveform.shape[1:] != (1, 80000):
            raise ValueError(f"Expected [B,1,80000], got {tuple(waveform.shape)}")
        if waveform.dtype != torch.float32:
            raise TypeError(f"This starter expects FP32 input, got {waveform.dtype}")

        batch_size, _, input_length = waveform.shape
        if valid_samples is None:
            valid_samples = torch.full((batch_size,), input_length,
                                       device=waveform.device, dtype=torch.long)
        else:
            valid_samples = torch.as_tensor(valid_samples, device=waveform.device,
                                            dtype=torch.long)
            if valid_samples.shape != (batch_size,):
                raise ValueError("valid_samples must have shape [B].")
            if torch.any(valid_samples < 1) or torch.any(valid_samples > input_length):
                raise ValueError("Each valid_samples value must be in [1, 80000].")

        sample_positions = torch.arange(input_length, device=waveform.device)
        mask = (sample_positions[None, :] < valid_samples[:, None]).float()
        shapes = {"input": tuple(waveform.shape)}

        x = self.sinc(waveform)
        mask = downsample_mask(mask, kernel_size=251, stride=10, padding=0)
        x = self.sinc_bn(torch.abs(x))
        shapes["sinc"] = tuple(x.shape)

        x = self.cnn1(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        shapes["cnn1"] = tuple(x.shape)

        x = self.cnn2(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        shapes["cnn2"] = tuple(x.shape)

        x = self.cnn3(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        shapes["cnn3"] = tuple(x.shape)

        x = x.transpose(1, 2).contiguous()  # [B, time, channels]
        x = self.feature_proj(x)             # [B, 997, 256]
        shapes["projection"] = tuple(x.shape)

        for i, block in enumerate(self.mamba_blocks, start=1):
            x = block(x)
            shapes[f"mamba_{i}"] = tuple(x.shape)

        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        shapes["embedding"] = tuple(embedding.shape)
        if return_shapes:
            return embedding, shapes
        return embedding


class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, num_mamba_blocks: int = 4,
                 mimo_rank: int = 4) -> None:
        super().__init__()
        self.encoder = AudioEncoder(num_mamba_blocks=num_mamba_blocks,
                                    mimo_rank=mimo_rank)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, waveform: torch.Tensor,
                valid_samples: torch.Tensor | None = None,
                return_shapes: bool = False):
        if return_shapes:
            embedding, shapes = self.encoder(waveform, valid_samples, return_shapes=True)
            logits = self.classifier(embedding)
            shapes["logits"] = tuple(logits.shape)
            return logits, embedding, shapes
        embedding = self.encoder(waveform, valid_samples)
        return self.classifier(embedding), embedding


def cuda_smoke_test() -> None:
    """Run once to verify the environment, MIMO kernel, forward, and backward."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check NVIDIA drivers and install a CUDA-enabled PyTorch wheel."
        )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    print(f"GPU: {props.name}")
    print(f"CUDA capability: {capability[0]}.{capability[1]}")
    print(f"VRAM: {props.total_memory / (1024 ** 3):.2f} GiB")

    # Keep the first test small. Compilation of MIMO kernels may take time on first use.
    batch_size = 2
    waveform = torch.randn(batch_size, 1, 80000, device=device, dtype=torch.float32)
    valid_samples = torch.tensor([80000, 59200], device=device, dtype=torch.long)
    labels = torch.tensor([0, 1], device=device, dtype=torch.long)

    model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=4)
    model = model.to(device=device, dtype=torch.float32)
    model.train()

    torch.cuda.reset_peak_memory_stats(device)
    logits, embedding, shapes = model(waveform, valid_samples, return_shapes=True)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    torch.cuda.synchronize(device)

    assert logits.shape == (batch_size, 4), logits.shape
    assert embedding.shape == (batch_size, 256), embedding.shape
    assert torch.isfinite(logits).all(), "Non-finite logits found."
    assert torch.isfinite(loss), "Non-finite loss found."

    print("\nTensor shapes:")
    for name, shape in shapes.items():
        print(f"  {name:>12}: {shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {n_params:,}")
    print(f"Smoke-test loss: {loss.item():.6f}")
    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated(device) / (1024 ** 3):.2f} GiB")
    print("MIMO forward/backward smoke test passed.")


if __name__ == "__main__":
    cuda_smoke_test()
