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


class MaskedMeanTopKPooling(nn.Module):
    """
    Combines Masked Global Mean Pooling with Top-K Peak-Activation Mean Pooling.
    Preserves continuous respiratory acoustics (mean) while preventing transient crackle
    bursts from being washed out or collapsing onto a single noisy spike (top-k).
    """
    def __init__(self, top_k: int = 32, mean_weight: float = 0.7, topk_weight: float = 0.3):
        super().__init__()
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        self.top_k = int(top_k)
        self.mean_weight = float(mean_weight)
        self.topk_weight = float(topk_weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        if mask is None:
            weights = torch.ones((B, L), device=x.device, dtype=x.dtype)
        else:
            weights = mask.clamp_min(0.0).to(dtype=x.dtype)

        valid_bool = weights > 0.0
        w_exp = weights.unsqueeze(-1)
        mean_pool = (x * w_exp).sum(dim=1) / w_exp.sum(dim=1).clamp_min(1e-6)

        k_eff = min(self.top_k, L)
        abs_scores = x.abs().masked_fill(~valid_bool.unsqueeze(-1), -1.0)
        _, topk_idx = torch.topk(abs_scores, k=k_eff, dim=1)
        gathered = torch.gather(x, dim=1, index=topk_idx)
        valid_topk = torch.gather(valid_bool.unsqueeze(-1).expand_as(x).to(dtype=x.dtype), dim=1, index=topk_idx)
        topk_pool = (gathered * valid_topk).sum(dim=1) / valid_topk.sum(dim=1).clamp_min(1.0)

        pooled = self.mean_weight * mean_pool + self.topk_weight * topk_pool

        # Saliency distribution over time for interpretability diagnostics
        energy = (x.pow(2).mean(dim=-1)) * valid_bool.to(dtype=x.dtype)
        saliency = energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return pooled, saliency

