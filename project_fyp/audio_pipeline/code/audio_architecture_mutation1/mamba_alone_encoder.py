import torch
import torch.nn as nn

try:
    from audio_architecture_mutation1.patch_embed import PatchEmbedding1d
    from audio_architecture_mutation1.mamba3_block import Mamba3ResidualBlock
except ImportError:
    try:
        from .patch_embed import PatchEmbedding1d
        from .mamba3_block import Mamba3ResidualBlock
    except ImportError:
        from patch_embed import PatchEmbedding1d
        from mamba3_block import Mamba3ResidualBlock


class AudioMambaAloneEncoder(nn.Module):
    """
    Pure Mamba-Alone Audio Encoder:
    Processes raw audio chunks directly through a linear 1D patch embedding
    and a deep stack of Mamba-3 SSM blocks (completely bypassing SincNet and CNNs).
    """

    def __init__(
        self,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        patch_size: int = 80,
        patch_stride: int = 80,
        embedding_dim: int = 256,
        num_mamba_blocks: int = 4,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        mimo_rank: int = 1,
        rope_fraction: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_samples = input_samples
        self.sample_rate = sample_rate
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embedding_dim = embedding_dim

        # Direct 1D Linear Patch Tokenizer (replaces SincNet & CNN frontend)
        self.patch_embed = PatchEmbedding1d(
            patch_size=patch_size,
            patch_stride=patch_stride,
            embedding_dim=embedding_dim,
            in_channels=1,
        )

        # Mamba-3 sequence modeling backbone
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(
                d_model=embedding_dim,
                d_state=d_state,
                expand=expand,
                headdim=headdim,
                mimo_rank=mimo_rank,
                rope_fraction=rope_fraction,
                dropout=dropout,
            )
            for _ in range(num_mamba_blocks)
        ])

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
            raise TypeError(f"This starter expects FP32 input, got {waveform.dtype}")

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

        # Direct patch tokenization without SincNet or CNN
        x, mask = self.patch_embed(waveform, mask=mask)
        shapes["patch_embed"] = tuple(x.shape)

        # Mamba-3 SSM sequence backbone
        for i, block in enumerate(self.mamba_blocks, start=1):
            x = block(x)
            shapes[f"mamba_{i}"] = tuple(x.shape)

        x = self.final_norm(x)

        # Mask-weighted temporal pooling
        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        shapes["embedding"] = tuple(embedding.shape)

        if return_shapes:
            return embedding, shapes
        return embedding
