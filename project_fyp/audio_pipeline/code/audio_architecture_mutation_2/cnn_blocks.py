import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvStem1d(nn.Module):
    """
    Initial 1D convolutional stem operating directly on raw 1D audio waveforms.
    Applies 1D convolution with LayerNorm across channels per timestep to preserve
    temporal isolation so zero-padded trailing silence never contaminates active frames.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 64,
        kernel_size: int = 11,
        stride: int = 5,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.negative_slope = negative_slope
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return F.leaky_relu(x, negative_slope=self.negative_slope)


class ResidualConvBlock(nn.Module):
    """
    1D Residual Convolutional Block with per-timestep LayerNorm across channels.
    Includes a 1x1 stride matching shortcut path and LeakyReLU activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 2,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
            ),
        )
        self.shortcut_norm = nn.LayerNorm(out_channels)
        self.negative_slope = negative_slope
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2)
        skip = self.shortcut(x)
        skip = self.shortcut_norm(skip.transpose(1, 2)).transpose(1, 2)
        return F.leaky_relu(main + skip, negative_slope=self.negative_slope)
