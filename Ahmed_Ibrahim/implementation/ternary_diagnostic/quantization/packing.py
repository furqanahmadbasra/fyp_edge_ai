"""2-bit storage for ternary weights: four values per byte, the layout used for deployment."""

import torch


def pack_ternary(values: torch.Tensor) -> torch.Tensor:
    """Packs a tensor of {-1, 0, +1} into a flat uint8 tensor (codes 0, 1, 2 in 2-bit fields)."""
    codes = (values.detach().reshape(-1).to(torch.int16) + 1).to(torch.uint8)
    if codes.numel() and (codes.max() > 2):
        raise ValueError("pack_ternary expects values in {-1, 0, +1}")
    pad = (-codes.numel()) % 4
    if pad:
        codes = torch.cat([codes, torch.ones(pad, dtype=torch.uint8, device=codes.device)])
    codes = codes.view(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)


def unpack_ternary(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of `pack_ternary`; returns an int8 tensor of the given shape."""
    numel = 1
    for dim in shape:
        numel *= dim
    fields = torch.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], dim=1).reshape(-1)
    return (fields[:numel].to(torch.int8) - 1).reshape(shape)
