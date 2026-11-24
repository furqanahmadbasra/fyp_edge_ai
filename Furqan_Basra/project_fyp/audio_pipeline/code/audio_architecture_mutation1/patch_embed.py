import torch
import torch.nn as nn

try:
    from audio_architecture_mutation1.pooling import downsample_mask
except ImportError:
    try:
        from .pooling import downsample_mask
    except ImportError:
        from pooling import downsample_mask


class PatchEmbedding1d(nn.Module):
    """
    Direct linear 1D patch embedding for raw waveform data.
    
    Replaces SincNet filterbanks and multi-layer CNN backbones with a single
    direct linear patch projection, converting continuous audio samples [B, 1, T]
    directly into token sequence vectors [B, L, D] for Mamba.
    """

    def __init__(
        self,
        patch_size: int = 80,
        patch_stride: int = 80,
        embedding_dim: int = 256,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if patch_size <= 0 or patch_stride <= 0:
            raise ValueError("patch_size and patch_stride must be positive.")
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embedding_dim = embedding_dim

        # 1D Linear patch projection
        self.proj = nn.Conv1d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_stride,
            bias=True,
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        Args:
            x: Raw audio waveform tensor of shape [B, 1, T].
            mask: Optional boolean or float mask of shape [B, T].
        Returns:
            tokens: Projected sequence of shape [B, L, embedding_dim].
            downsampled_mask: Updated mask of shape [B, L] if mask was given, else None.
        """
        # [B, 1, T] -> [B, D, L]
        tokens = self.proj(x)
        # [B, D, L] -> [B, L, D]
        tokens = tokens.transpose(1, 2).contiguous()
        tokens = self.norm(tokens)

        downsampled_mask = None
        if mask is not None:
            downsampled_mask = downsample_mask(
                mask, kernel_size=self.patch_size, stride=self.patch_stride
            )

        return tokens, downsampled_mask
