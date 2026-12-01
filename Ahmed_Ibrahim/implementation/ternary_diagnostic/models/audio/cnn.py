"""Ternary residual 1D CNN that detects short local events such as crackles and wheeze onsets."""

from collections.abc import Sequence

import torch
from torch import nn

from ...quantization import BitConv1d


class TernaryResidualBlock1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: tuple[int, int], stride: int = 2,
                 activation_bits: int = 8, eps: float = 1e-5) -> None:
        super().__init__()
        k1, k2 = kernels
        self.conv1 = BitConv1d(in_channels, out_channels, k1, stride=stride, padding=k1 // 2,
                               activation_bits=activation_bits, eps=eps)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = BitConv1d(out_channels, out_channels, k2, padding=k2 // 2,
                               activation_bits=activation_bits, eps=eps)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.skip = BitConv1d(in_channels, out_channels, 1, stride=stride, activation_bits=activation_bits, eps=eps)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.skip(x))


class TernaryCNN1d(nn.Module):
    """Stack of residual blocks; each block halves the time resolution."""

    def __init__(self, in_channels: int, channels: Sequence[int], kernels: Sequence[tuple[int, int]],
                 activation_bits: int = 8, eps: float = 1e-5) -> None:
        super().__init__()
        if len(channels) != len(kernels):
            raise ValueError("channels and kernels must have the same length")
        blocks, prev = [], in_channels
        for out, ks in zip(channels, kernels):
            blocks.append(TernaryResidualBlock1d(prev, out, tuple(ks), 2, activation_bits, eps))
            prev = out
        self.blocks = nn.Sequential(*blocks)
        self.out_channels = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)
