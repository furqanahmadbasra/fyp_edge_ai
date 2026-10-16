import torch
import torch.nn as nn

try:
    from audio_architecture_mutation_2.cnn_blocks import ConvStem1d, ResidualConvBlock
    from audio_architecture_mutation_2.pooling import downsample_mask
except ImportError:
    try:
        from .cnn_blocks import ConvStem1d, ResidualConvBlock
        from .pooling import downsample_mask
    except ImportError:
        from cnn_blocks import ConvStem1d, ResidualConvBlock
        from pooling import downsample_mask


class AudioCNNAloneEncoder(nn.Module):
    """
    Pure 1D CNN Audio Encoder:
    Processes raw audio chunks directly through a deep stack of 1D convolutional
    and residual blocks (completely bypassing SincNet and Mamba).
    """

    def __init__(
        self,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        stem_channels: int = 64,
        stem_kernel_size: int = 11,
        stem_stride: int = 5,
        stage_channels: tuple[int, ...] = (96, 128, 192, 256, 256),
        stage_strides: tuple[int, ...] = (2, 2, 2, 2, 2),
        num_refinement_blocks: int = 2,
        embedding_dim: int = 256,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.input_samples = input_samples
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim

        # 1. Initial 1D Convolutional Stem directly on raw audio
        self.stem = ConvStem1d(
            in_channels=1,
            out_channels=stem_channels,
            kernel_size=stem_kernel_size,
            stride=stem_stride,
        )

        # 2. Multi-stage 1D Residual Convolutional Backbone
        stages = []
        in_c = stem_channels
        for out_c, stride in zip(stage_channels, stage_strides):
            stages.append(
                ResidualConvBlock(
                    in_channels=in_c,
                    out_channels=out_c,
                    kernel_size=kernel_size,
                    stride=stride,
                )
            )
            in_c = out_c

        # 3. Refinement 1D Residual Blocks (stride=1)
        for _ in range(num_refinement_blocks):
            stages.append(
                ResidualConvBlock(
                    in_channels=in_c,
                    out_channels=in_c,
                    kernel_size=kernel_size,
                    stride=1,
                )
            )

        self.stages = nn.ModuleList(stages)

        # 4. Feature projection (if last stage channels != embedding_dim)
        if in_c != embedding_dim:
            self.proj = nn.Linear(in_c, embedding_dim)
        else:
            self.proj = nn.Identity()

        self.final_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        waveform: torch.Tensor,
        valid_samples: torch.Tensor | None = None,
        return_shapes: bool = False,
    ):
        if waveform.ndim != 3 or waveform.shape[1:] != (1, self.input_samples):
            raise ValueError(
                f"Expected [B, 1, {self.input_samples}], got {tuple(waveform.shape)}"
            )
        if waveform.dtype != torch.float32:
            raise TypeError(f"Expected FP32 input, got {waveform.dtype}")

        batch_size, _, input_length = waveform.shape
        if valid_samples is None:
            valid_samples = torch.full(
                (batch_size,), input_length, device=waveform.device, dtype=torch.long
            )
        else:
            valid_samples = torch.as_tensor(
                valid_samples, device=waveform.device, dtype=torch.long
            )
            if valid_samples.shape != (batch_size,):
                raise ValueError("valid_samples must have shape [B].")
            if torch.any(valid_samples < 1) or torch.any(valid_samples > input_length):
                raise ValueError(
                    f"Each valid_samples value must be in [1, {self.input_samples}]."
                )

        sample_positions = torch.arange(input_length, device=waveform.device)
        mask = (sample_positions[None, :] < valid_samples[:, None]).float()
        shapes = {"input": tuple(waveform.shape)}

        # 1. Stem
        x = self.stem(waveform)
        mask = downsample_mask(
            mask,
            kernel_size=self.stem.kernel_size,
            stride=self.stem.stride,
            padding=self.stem.padding,
        )
        shapes["stem"] = tuple(x.shape)

        # 2. Residual CNN Stages
        for idx, stage in enumerate(self.stages, start=1):
            x = stage(x)
            mask = downsample_mask(
                mask,
                kernel_size=stage.kernel_size,
                stride=stage.stride,
                padding=stage.padding,
            )
            shapes[f"stage_{idx}"] = tuple(x.shape)

        # 3. Transpose to [B, time, channels] and apply projection/norm
        x = x.transpose(1, 2).contiguous()
        x = self.proj(x)
        x = self.final_norm(x)
        shapes["projected"] = tuple(x.shape)

        # 4. Mask-weighted temporal average pooling
        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        shapes["embedding"] = tuple(embedding.shape)

        if return_shapes:
            return embedding, shapes
        return embedding
