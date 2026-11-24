import math
import torch
import torch.nn as nn

try:
    from audio_architecture_mutation_3.patch_embed import PatchEmbedding1d
    from audio_architecture_mutation_3.transformer_blocks import PreLNTransformerBlock
except ImportError:
    try:
        from .patch_embed import PatchEmbedding1d
        from .transformer_blocks import PreLNTransformerBlock
    except ImportError:
        from patch_embed import PatchEmbedding1d
        from transformer_blocks import PreLNTransformerBlock


class AudioTransformerAloneEncoder(nn.Module):
    """
    Pure 1D Audio Transformer Encoder:
    Processes raw audio chunks through 1D patch embedding, learnable positional embeddings,
    and a deep stack of Pre-LayerNorm Self-Attention Transformer blocks.
    Bypasses SincNet, CNNs, and Mamba completely.
    """

    def __init__(
        self,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        patch_size: int = 80,
        patch_stride: int = 80,
        embedding_dim: int = 256,
        num_layers: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_samples = input_samples
        self.sample_rate = sample_rate
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embedding_dim = embedding_dim

        # 1. 1D Linear Patch Tokenizer
        self.patch_embed = PatchEmbedding1d(
            patch_size=patch_size,
            patch_stride=patch_stride,
            embedding_dim=embedding_dim,
            in_channels=1,
        )

        max_tokens = input_samples // patch_stride
        self.max_tokens = max_tokens

        # 2. Learnable Positional Embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, embedding_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        # 3. Stack of Pre-LN Transformer Encoder Blocks
        self.blocks = nn.ModuleList([
            PreLNTransformerBlock(
                d_model=embedding_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        # 4. Final Normalization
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

        # 1. 1D Patch Tokenization
        tokens, mask = self.patch_embed(waveform, mask=mask)
        shapes["tokens"] = tuple(tokens.shape)

        num_tokens = tokens.shape[1]
        x = tokens + self.pos_embed[:, :num_tokens, :]
        x = self.pos_drop(x)

        # 2. Key Padding Mask: True for padded positions
        key_padding_mask = (mask < 0.5) if mask is not None else None

        # 3. Transformer Encoder Blocks
        for idx, block in enumerate(self.blocks, start=1):
            x = block(x, key_padding_mask=key_padding_mask)
            shapes[f"transformer_block_{idx}"] = tuple(x.shape)

        x = self.final_norm(x)

        # 4. Mask-weighted temporal pooling
        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        shapes["embedding"] = tuple(embedding.shape)

        if return_shapes:
            return embedding, shapes
        return embedding
