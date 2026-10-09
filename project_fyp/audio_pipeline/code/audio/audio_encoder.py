import torch
import torch.nn as nn

from audio.sincnet import SincConv1d
from audio.cnn_blocks import ResidualConvBlock
from audio.mamba3 import Mamba3ResidualBlock
from audio.pooling import downsample_mask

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
