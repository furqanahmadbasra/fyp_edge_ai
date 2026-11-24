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


class DualScaleFrontend(nn.Module):
    """
    Dual-Scale Multi-Resolution Feature Extractor.
    - Fast Stream (k=3, stride=2): High temporal resolution to capture short discontinuous
      crackles (<15-20ms) characteristic of Pneumonia.
    - Slow Stream (k=9, stride=2): Broad temporal receptive field to capture continuous
      harmonic wheezes and rhonchi (>100ms) characteristic of COPD.
    - Fusion Layer: Channel concatenation followed by 1x1 conv, LayerNorm, and LeakyReLU.
    """
    def __init__(
        self,
        in_channels: int = 80,
        fast_channels: tuple[int, int, int] = (48, 64, 96),
        slow_channels: tuple[int, int, int] = (48, 64, 96),
        fused_channels: int = 192,
    ) -> None:
        super().__init__()
        # Fast Stream (k=3): Preserves sharp transient spikes
        self.fast_cnn1 = ResidualConvBlock(in_channels, fast_channels[0], kernel_size=3, stride=2)
        self.fast_cnn2 = ResidualConvBlock(fast_channels[0], fast_channels[1], kernel_size=3, stride=2)
        self.fast_cnn3 = ResidualConvBlock(fast_channels[1], fast_channels[2], kernel_size=3, stride=2)

        # Slow Stream (k=9): Captures continuous harmonic envelopes
        self.slow_cnn1 = ResidualConvBlock(in_channels, slow_channels[0], kernel_size=9, stride=2)
        self.slow_cnn2 = ResidualConvBlock(slow_channels[0], slow_channels[1], kernel_size=9, stride=2)
        self.slow_cnn3 = ResidualConvBlock(slow_channels[1], slow_channels[2], kernel_size=9, stride=2)

        # Multi-Scale Fusion
        concat_channels = fast_channels[2] + slow_channels[2]  # 96 + 96 = 192
        self.fusion_conv = nn.Conv1d(concat_channels, fused_channels, kernel_size=1, bias=False)
        self.fusion_norm = nn.LayerNorm(fused_channels)
        self.fusion_act = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Fast Stream
        f1 = self.fast_cnn1(x)
        f2 = self.fast_cnn2(f1)
        f3 = self.fast_cnn3(f2)

        # Slow Stream
        s1 = self.slow_cnn1(x)
        s2 = self.slow_cnn2(s1)
        s3 = self.slow_cnn3(s2)

        # Multi-Scale Fusion
        fused = torch.cat([f3, s3], dim=1)  # [B, 192, L]
        fused = self.fusion_norm(self.fusion_conv(fused).transpose(1, 2)).transpose(1, 2)
        fused = self.fusion_act(fused)
        return fused, f3, s3

