import torch
import torch.nn as nn
import torch.nn.functional as F

def downsample_mask(mask: torch.Tensor, kernel_size: int, stride: int,
                    padding: int = 0) -> torch.Tensor:
    """Propagate fractional validity through a temporal receptive field.

    mask is [B, L] with 1 for real samples/tokens and 0 for padding.
    Returned values are proportions in [0,1]; pooling uses them as weights.
    """
    mask = mask.unsqueeze(1).float()
    return F.avg_pool1d(mask, kernel_size=kernel_size, stride=stride,
                        padding=padding, count_include_pad=False).squeeze(1)


class TemporalAttentionPooling(nn.Module):
    """
    Learned Temporal Attention Pooling for Respiratory Acoustic Events.
    Spotlights short transient crackles (<20ms) or extended musical wheezes
    without diluting pathological signatures through arithmetic averaging.
    """
    def __init__(self, d_model: int = 256, attn_hidden: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1, bias=False)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, L, d_model] sequence of token embeddings from Mamba-3
            mask: [B, L] validity mask (1.0 for valid audio, 0.0 for padding)
        Returns:
            pooled: [B, d_model] attention-weighted chunk embedding
            attn_weights: [B, L] normalized attention distribution across time
        """
        scores = self.proj(x)  # [B, L, 1]
        if mask is not None:
            mask_exp = mask.unsqueeze(-1)  # [B, L, 1]
            scores = scores.masked_fill(mask_exp <= 0.0, -1e9)
        attn_weights = torch.softmax(scores, dim=1)  # [B, L, 1]
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        pooled = torch.sum(x * attn_weights, dim=1)  # [B, d_model]
        return pooled, attn_weights.squeeze(-1)

