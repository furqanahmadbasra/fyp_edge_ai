import torch
import torch.nn.functional as F


def downsample_mask(
    mask: torch.Tensor, kernel_size: int, stride: int, padding: int = 0
) -> torch.Tensor:
    """Propagate fractional validity through a temporal receptive field.

    mask is [B, L] with 1 for real samples/tokens and 0 for padding.
    Returned values are proportions in [0,1]; pooling uses them as weights.
    """
    mask = mask.unsqueeze(1).float()
    return F.avg_pool1d(
        mask,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        count_include_pad=False,
    ).squeeze(1)
