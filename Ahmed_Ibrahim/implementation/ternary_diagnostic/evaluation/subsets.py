"""The seven non-empty combinations of the three input modalities."""

from itertools import combinations

import torch

from ..constants import MODALITIES, MODALITY_INDEX

ALL_SUBSETS: tuple[tuple[str, ...], ...] = tuple(
    subset for size in range(1, len(MODALITIES) + 1) for subset in combinations(MODALITIES, size)
)


def subset_name(subset: tuple[str, ...]) -> str:
    return "+".join(subset)


def availability_mask(subset: tuple[str, ...], batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    mask = torch.zeros(batch_size, len(MODALITIES), dtype=torch.bool, device=device)
    for modality in subset:
        mask[:, MODALITY_INDEX[modality]] = True
    return mask
