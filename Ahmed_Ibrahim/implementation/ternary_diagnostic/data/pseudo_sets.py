"""Class-consistent pseudo-sets for fusion training and evaluation.

A pseudo-set draws one sample per modality with the same label from different patients (the datasets
share no patients). Members are then hidden by modality dropout, and a small share of sets receive one
member of a different class so that fusion does not learn that the branches always agree. Pseudo-sets
are weak supervision, not real multimodal patient records.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from ..constants import MODALITIES, NUM_CLASSES
from .modality_dropout import sample_available


class EmbeddingBank(Dataset):
    """Precomputed branch embeddings of one modality, so fusion can be trained without the encoders."""

    def __init__(self, embeddings: torch.Tensor, quality: torch.Tensor, labels: torch.Tensor) -> None:
        if not (len(embeddings) == len(quality) == len(labels)):
            raise ValueError("embeddings, quality and labels must have the same length")
        self.embeddings = embeddings.float()
        self.quality = quality.float()
        self.label_tensor = labels.long()

    def __len__(self) -> int:
        return len(self.label_tensor)

    @property
    def labels(self) -> list[int]:
        return self.label_tensor.tolist()

    def __getitem__(self, i: int) -> dict:
        return {"embedding": self.embeddings[i], "quality": self.quality[i], "label": int(self.label_tensor[i])}

    def state(self) -> dict[str, torch.Tensor]:
        return {"embeddings": self.embeddings, "quality": self.quality, "labels": self.label_tensor}

    @classmethod
    def from_state(cls, state: dict[str, torch.Tensor]) -> EmbeddingBank:
        return cls(state["embeddings"], state["quality"], state["labels"])


class PseudoSetDataset(Dataset):
    """Items: {"label", "members": {modality: source item}, "conflict"}.

    `subset` fixes the available modalities (used to evaluate each of the seven input combinations);
    otherwise modality dropout decides. The same (seed, epoch, index) always gives the same set.
    """

    def __init__(self, sources: dict[str, Dataset], num_sets: int, modality_dropout: float = 0.4,
                 conflict_prob: float = 0.15, seed: int = 0, subset: Sequence[str] | None = None,
                 num_classes: int = NUM_CLASSES) -> None:
        self.sources = sources
        self.num_sets = num_sets
        self.modality_dropout = modality_dropout
        self.conflict_prob = conflict_prob
        self.seed = seed
        self.epoch = 0
        self.subset = tuple(subset) if subset else None
        self.by_class: dict[str, dict[int, list[int]]] = {}
        for modality, source in sources.items():
            groups: dict[int, list[int]] = defaultdict(list)
            for index, label in enumerate(source.labels):
                groups[int(label)].append(index)
            self.by_class[modality] = dict(groups)
        required = self.subset or tuple(sources)
        if self.subset and set(self.subset) - set(sources):
            raise ValueError(f"subset {self.subset} uses modalities without a source")
        if self.subset:
            self.classes = [c for c in range(num_classes) if all(self.by_class[m].get(c) for m in required)]
        else:
            self.classes = [c for c in range(num_classes) if any(self.by_class[m].get(c) for m in required)]
        if not self.classes:
            raise ValueError("no class has samples in the requested modalities")

    def __len__(self) -> int:
        return self.num_sets

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rng(self, index: int) -> random.Random:
        return random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + index)

    def _draw(self, modality: str, label: int, rng: random.Random) -> dict:
        indices = self.by_class[modality][label]
        return self.sources[modality][indices[rng.randrange(len(indices))]]

    def __getitem__(self, index: int) -> dict:
        rng = self._rng(index)
        label = self.classes[rng.randrange(len(self.classes))]
        if self.subset:
            available = list(self.subset)
        else:
            present = [m for m in MODALITIES if m in self.sources and self.by_class[m].get(label)]
            available = sample_available(present, self.modality_dropout, rng)
        members = {m: self._draw(m, label, rng) for m in available}
        conflict = False
        if len(available) >= 2 and rng.random() < self.conflict_prob:
            modality = available[rng.randrange(len(available))]
            others = [c for c in self.by_class[modality] if c != label]
            if others:
                members[modality] = self._draw(modality, others[rng.randrange(len(others))], rng)
                conflict = True
        return {"label": label, "members": members, "conflict": conflict}
