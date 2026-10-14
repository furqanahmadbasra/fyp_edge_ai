import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualConvBlock(nn.Module):
    """One stride-2 Conv1d main path plus a matching 1x1 residual path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5,
                 stride: int = 2, negative_slope: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.norm = nn.LayerNorm(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1,
                      stride=stride, bias=False),
        )
        self.shortcut_norm = nn.LayerNorm(out_channels)
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2)
        skip = self.shortcut(x)
        skip = self.shortcut_norm(skip.transpose(1, 2)).transpose(1, 2)
        return F.leaky_relu(main + skip, negative_slope=self.negative_slope)
