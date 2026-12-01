"""Class-balanced sampling for the imbalanced datasets (for example, most ICBHI recordings are COPD)."""

from collections import Counter
from collections.abc import Sequence

import torch
from torch.utils.data import WeightedRandomSampler


def class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1 over the classes that occur."""
    counts = Counter(int(label) for label in labels)
    weights = torch.zeros(num_classes)
    for label, count in counts.items():
        weights[label] = 1.0 / count
    present = weights > 0
    weights[present] = weights[present] / weights[present].mean()
    return weights


def patient_class_weights(labels: Sequence[int], patients: Sequence[str]) -> torch.Tensor:
    """Sample weights so that every class has the same total weight and, inside a class, every patient has the same
    weight. Without the second part a patient with 112 windows counts as much as 20 patients with 5 windows each."""
    owner: dict[str, int] = {}
    windows: Counter = Counter()
    for label, patient in zip(labels, patients):
        owner.setdefault(patient, int(label))
        windows[patient] += 1
    patients_per_class = Counter(owner.values())
    return torch.tensor([1.0 / (patients_per_class[owner[p]] * windows[p]) for p in patients], dtype=torch.double)


def patient_balanced_sampler(labels: Sequence[int], patients: Sequence[str], num_samples: int | None = None,
                             seed: int = 0) -> WeightedRandomSampler:
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(patient_class_weights(labels, patients), num_samples or len(labels),
                                 replacement=True, generator=generator)


def class_balanced_sampler(labels: Sequence[int], num_samples: int | None = None,
                           seed: int = 0) -> WeightedRandomSampler:
    counts = Counter(int(label) for label in labels)
    sample_weights = torch.tensor([1.0 / counts[int(label)] for label in labels], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(sample_weights, num_samples or len(labels), replacement=True, generator=generator)
