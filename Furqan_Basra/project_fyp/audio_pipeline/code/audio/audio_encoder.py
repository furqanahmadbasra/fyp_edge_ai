import torch
import torch.nn as nn

from audio.sincnet import SincConv1d
from audio.cnn_blocks import ResidualConvBlock, DualScaleFrontend
from audio.mamba3 import Mamba3ResidualBlock
from audio.pooling import downsample_mask, TemporalAttentionPooling

class AudioEncoder(nn.Module):
    """
    Fixed-length waveform -> chunk embedding, all in FP32.
    Upgraded for Run 9 with:
    - Solution C: Dual-Scale Multi-Resolution Frontend (Fast 15ms Crackle Stream + Slow Wheeze Stream)
    - Solution A: Temporal Attention Pooling Layer (Spotlights focal acoustic events)
    """

    def __init__(
        self,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        sinc_filters: int = 80,
        sinc_kernel_size: int = 251,
        sinc_stride: int = 10,
        use_abs: bool = True,
        fast_channels: tuple[int, int, int] = (48, 64, 96),
        slow_channels: tuple[int, int, int] = (48, 64, 96),
        fused_channels: int = 192,
        embedding_dim: int = 256,
        num_mamba_blocks: int = 4,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        mimo_rank: int = 1,
        rope_fraction: float = 0.5,
        attn_hidden: int = 64,
        # Backward compatibility parameters
        cnn_channels: tuple[int, int, int] | None = None,
        cnn_kernel_size: int = 5,
        cnn_stride: int = 2,
        cnn_padding: int = 2,
    ) -> None:
        super().__init__()
        self.input_samples = input_samples
        self.embedding_dim = embedding_dim
        self.use_abs = use_abs

        # 1. SincNet Learnable Mel-Bandpass Filterbank
        self.sinc = SincConv1d(
            out_channels=sinc_filters,
            kernel_size=sinc_kernel_size,
            stride=sinc_stride,
            sample_rate=sample_rate,
        )
        self.sinc_norm = nn.LayerNorm(sinc_filters)

        # 2. Dual-Scale Multi-Resolution Frontend (Solution C)
        self.frontend = DualScaleFrontend(
            in_channels=sinc_filters,
            fast_channels=fast_channels,
            slow_channels=slow_channels,
            fused_channels=fused_channels,
        )
        # Aliases for backward compatibility
        self.cnn1 = self.frontend.fast_cnn1
        self.cnn2 = self.frontend.fast_cnn2
        self.cnn3 = self.frontend.fast_cnn3

        # 3. Projection to SSM Embedding Space
        self.feature_proj = nn.Linear(fused_channels, embedding_dim)

        # 4. Deep Mamba-3 SSM Sequence Modeling Blocks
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

        # 5. Temporal Attention Pooling (Solution A)
        self.attn_pool = TemporalAttentionPooling(
            d_model=embedding_dim,
            attn_hidden=attn_hidden,
        )

    def forward(
        self,
        waveform: torch.Tensor,
        valid_samples: torch.Tensor | None = None,
        return_shapes: bool = False,
        return_attention: bool = False,
    ):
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

        # SincNet decomposition
        x = self.sinc(waveform)
        mask = downsample_mask(
            mask, kernel_size=self.sinc.kernel_size, stride=self.sinc.stride
        )
        if self.use_abs:
            x = torch.abs(x)
        x = self.sinc_norm(x.transpose(1, 2)).transpose(1, 2)
        shapes["sinc"] = tuple(x.shape)

        # Dual-Scale Multi-Resolution Frontend (Fast Stream + Slow Stream)
        fused, f3, s3 = self.frontend(x)
        # Propagate mask through 3 stride-2 stages
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)

        shapes["fast_stream"] = tuple(f3.shape)
        shapes["slow_stream"] = tuple(s3.shape)
        shapes["fused_frontend"] = tuple(fused.shape)

        # Linear projection to Mamba embedding dim
        x = fused.transpose(1, 2).contiguous()  # [B, L, 192]
        x = self.feature_proj(x)                 # [B, L, 256]
        shapes["projection"] = tuple(x.shape)

        # Mamba-3 SSM sequence mixing
        for i, block in enumerate(self.mamba_blocks, start=1):
            x = block(x)
            shapes[f"mamba_{i}"] = tuple(x.shape)

        # Temporal Attention Pooling (Solution A)
        embedding, attn_weights = self.attn_pool(x, mask)
        shapes["attention_weights"] = tuple(attn_weights.shape)
        shapes["embedding"] = tuple(embedding.shape)

        if return_shapes:
            return embedding, shapes
        if return_attention:
            return embedding, attn_weights
        return embedding
