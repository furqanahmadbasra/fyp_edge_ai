"""Batch assembly for single-modality batches, raw pseudo-sets and cached-embedding pseudo-sets."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..constants import IGNORE_INDEX, MODALITIES, NUM_MODALITIES
from ..models.system import MultimodalBatch


def _labels(items: list[dict], key: str = "label") -> torch.Tensor:
    return torch.tensor([int(item.get(key, IGNORE_INDEX)) for item in items], dtype=torch.long)


def pad_ids(sequences: list[torch.Tensor], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(1, max((len(s) for s in sequences), default=1))
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    mask = torch.zeros(len(sequences), length, dtype=torch.bool)
    for row, seq in enumerate(sequences):
        ids[row, :len(seq)] = seq
        mask[row, :len(seq)] = True
    return ids, mask


def collate_audio(items: list[dict]) -> dict:
    return {
        "waveform": torch.stack([item["waveform"] for item in items]),
        "label": _labels(items),
        "cycle_label": _labels(items, "cycle_label"),
        "source_id": _labels(items, "source_id"),
        "quality": torch.stack([item["quality"] for item in items]),
        "patient_id": [item["patient_id"] for item in items],
        "source": [item.get("source", "") for item in items],
    }


def collate_image(items: list[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in items]),
        "label": _labels(items),
        "quality": torch.stack([item["quality"] for item in items]),
        "patient_id": [item["patient_id"] for item in items],
        "source": [item.get("source", "") for item in items],
    }


def collate_text(items: list[dict]) -> dict:
    ids, mask = pad_ids([item["ids"] for item in items])
    return {
        "ids": ids,
        "mask": mask,
        "text": [item["text"] for item in items],
        "label": _labels(items),
        "quality": torch.stack([item["quality"] for item in items]),
        "patient_id": [item["patient_id"] for item in items],
        "source": [item.get("source", "") for item in items],
    }


COLLATE_FUNCTIONS = {"audio": collate_audio, "image": collate_image, "text": collate_text}


def _stack_with_zeros(values: list[torch.Tensor | None]) -> torch.Tensor | None:
    template = next((v for v in values if v is not None), None)
    if template is None:
        return None
    return torch.stack([v if v is not None else torch.zeros_like(template) for v in values])


def _quality_tensor(sets: list[dict]) -> torch.Tensor:
    widths = [m["quality"].numel() for s in sets for m in s["members"].values()]
    q = torch.zeros(len(sets), NUM_MODALITIES, max(widths, default=1))
    for row, s in enumerate(sets):
        for index, modality in enumerate(MODALITIES):
            member = s["members"].get(modality)
            if member is not None:
                q[row, index, :member["quality"].numel()] = member["quality"]
    return q


def _availability(sets: list[dict]) -> torch.Tensor:
    return torch.tensor([[m in s["members"] for m in MODALITIES] for s in sets], dtype=torch.bool)


def _member_labels(sets: list[dict]) -> torch.Tensor:
    """The true class of every member; differs from the set label for conflicting members."""
    return torch.tensor([[int(s["members"][m]["label"]) if m in s["members"] else IGNORE_INDEX
                          for m in MODALITIES] for s in sets], dtype=torch.long)


def collate_pseudo_sets(sets: list[dict]) -> MultimodalBatch:
    """Raw pseudo-sets -> MultimodalBatch; missing members become zero rows marked unavailable."""
    def member(s, modality, key):
        m = s["members"].get(modality)
        return m[key] if m is not None else None

    texts = [member(s, "text", "ids") for s in sets]
    ids = mask = None
    if any(t is not None for t in texts):
        ids, mask = pad_ids([t if t is not None else torch.zeros(0, dtype=torch.long) for t in texts])
    return MultimodalBatch(
        available=_availability(sets),
        quality=_quality_tensor(sets),
        labels=_labels(sets),
        waveform=_stack_with_zeros([member(s, "audio", "waveform") for s in sets]),
        image=_stack_with_zeros([member(s, "image", "image") for s in sets]),
        ids=ids,
        mask=mask,
        conflict=torch.tensor([bool(s["conflict"]) for s in sets]),
        member_labels=_member_labels(sets),
    )


@dataclass
class CachedSetBatch:
    """Pseudo-sets built from EmbeddingBank members: branch embeddings instead of raw inputs."""

    embeddings: dict[str, torch.Tensor]
    available: torch.Tensor
    quality: torch.Tensor
    labels: torch.Tensor
    conflict: torch.Tensor
    member_labels: torch.Tensor

    def to(self, device: torch.device | str) -> CachedSetBatch:
        return CachedSetBatch(
            embeddings={m: v.to(device) for m, v in self.embeddings.items()},
            available=self.available.to(device), quality=self.quality.to(device), labels=self.labels.to(device),
            conflict=self.conflict.to(device), member_labels=self.member_labels.to(device),
        )


def make_cached_collate(dims: dict[str, int]):
    """Returns a collate function; `dims` gives the embedding width of each modality."""
    def collate(sets: list[dict]) -> CachedSetBatch:
        embeddings = {}
        for modality in MODALITIES:
            rows = [s["members"].get(modality) for s in sets]
            embeddings[modality] = torch.stack([
                r["embedding"] if r is not None else torch.zeros(dims[modality]) for r in rows
            ])
        return CachedSetBatch(embeddings=embeddings, available=_availability(sets), quality=_quality_tensor(sets),
                              labels=_labels(sets), conflict=torch.tensor([bool(s["conflict"]) for s in sets]),
                              member_labels=_member_labels(sets))
    return collate
