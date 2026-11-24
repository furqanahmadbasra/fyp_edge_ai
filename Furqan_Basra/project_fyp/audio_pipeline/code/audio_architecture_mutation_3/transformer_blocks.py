import torch
import torch.nn as nn


class PreLNTransformerBlock(nn.Module):
    """
    Pre-LayerNorm Transformer Encoder Block with Multi-Head Self-Attention
    and MLP feed-forward network. Pre-LN ensures stable gradient flow
    and faster convergence on audio token sequences.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, L, D]
            key_padding_mask: Boolean tensor of shape [B, L] where True indicates padding.
        Returns:
            Tensor of shape [B, L, D]
        """
        # Pre-LN Self-Attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            query=normed,
            key=normed,
            value=normed,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout1(attn_out)

        # Pre-LN MLP
        x = x + self.mlp(self.norm2(x))

        # Ensure padded positions remain strictly zero
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return x
