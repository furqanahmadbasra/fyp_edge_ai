import torch
import torch.nn as nn

from audio.sincnet import SincConv1d
from audio.cnn_blocks import ResidualConvBlock
from audio.mamba3 import Mamba3ResidualBlock
from audio.pooling import downsample_mask

class AudioEncoder(nn.Module):
    """Fixed-length waveform -> chunk embedding, all in FP32."""

    def __init__(
        self,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        sinc_filters: int = 80,
        sinc_kernel_size: int = 251,
        sinc_stride: int = 10,
        use_abs: bool = True,
        cnn_channels: tuple[int, int, int] = (96, 128, 192),
        cnn_kernel_size: int = 5,
        cnn_stride: int = 2,
        cnn_padding: int = 2,
        embedding_dim: int = 256,
        num_mamba_blocks: int = 4,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        mimo_rank: int = 1,
        rope_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        if len(cnn_channels) != 3:
            raise ValueError("cnn_channels must contain exactly three output widths.")
        if cnn_padding != cnn_kernel_size // 2:
            raise ValueError("cnn_padding must preserve the configured odd-kernel shape.")
        self.input_samples = input_samples
        self.embedding_dim = embedding_dim
        self.use_abs = use_abs
        self.sinc = SincConv1d(
            out_channels=sinc_filters,
            kernel_size=sinc_kernel_size,
            stride=sinc_stride,
            sample_rate=sample_rate,
        )
        self.sinc_norm = nn.LayerNorm(sinc_filters)
        self.cnn1 = ResidualConvBlock(
            sinc_filters, cnn_channels[0], kernel_size=cnn_kernel_size,
            stride=cnn_stride,
        )
        self.cnn2 = ResidualConvBlock(
            cnn_channels[0], cnn_channels[1], kernel_size=cnn_kernel_size,
            stride=cnn_stride,
        )
        self.cnn3 = ResidualConvBlock(
            cnn_channels[1], cnn_channels[2], kernel_size=cnn_kernel_size,
            stride=cnn_stride,
        )
        self.feature_proj = nn.Linear(cnn_channels[2], embedding_dim)
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(
                d_model=embedding_dim,
                d_state=d_state,
                expand=expand,
                headdim=headdim,
                mimo_rank=mimo_rank,
                rope_fraction=rope_fraction,
            )
            for _ in range(num_mamba_blocks)
        ])

    def forward(self, waveform: torch.Tensor,
                valid_samples: torch.Tensor | None = None,
                return_shapes: bool = False):
        if waveform.ndim != 3 or waveform.shape[1:] != (1, self.input_samples):
            raise ValueError(
                f"Expected [B,1,{self.input_samples}], got {tuple(waveform.shape)}"
            )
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
                raise ValueError(
                    f"Each valid_samples value must be in [1, {self.input_samples}]."
                )

        sample_positions = torch.arange(input_length, device=waveform.device)
        mask = (sample_positions[None, :] < valid_samples[:, None]).float()
        shapes = {"input": tuple(waveform.shape)}

        x = self.sinc(waveform)
        mask = downsample_mask(
            mask, kernel_size=self.sinc.kernel_size, stride=self.sinc.stride
        )
        if self.use_abs:
            x = torch.abs(x)
        x = self.sinc_norm(x.transpose(1, 2)).transpose(1, 2)
        shapes["sinc"] = tuple(x.shape)

        x = self.cnn1(x)
        mask = downsample_mask(
            mask, kernel_size=self.cnn1.conv.kernel_size[0],
            stride=self.cnn1.conv.stride[0], padding=self.cnn1.conv.padding[0],
        )
        shapes["cnn1"] = tuple(x.shape)

        x = self.cnn2(x)
        mask = downsample_mask(
            mask, kernel_size=self.cnn2.conv.kernel_size[0],
            stride=self.cnn2.conv.stride[0], padding=self.cnn2.conv.padding[0],
        )
        shapes["cnn2"] = tuple(x.shape)

        x = self.cnn3(x)
        mask = downsample_mask(
            mask, kernel_size=self.cnn3.conv.kernel_size[0],
            stride=self.cnn3.conv.stride[0], padding=self.cnn3.conv.padding[0],
        )
        shapes["cnn3"] = tuple(x.shape)

        x = x.transpose(1, 2).contiguous()  # [B, time, channels]
        x = self.feature_proj(x)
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
