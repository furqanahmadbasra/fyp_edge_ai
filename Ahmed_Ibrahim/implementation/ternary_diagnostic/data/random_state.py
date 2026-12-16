"""Augmentation randomness that stays independent across DataLoader worker processes."""

import random

from torch.utils.data import get_worker_info


class WorkerAwareRandom:
    """A random.Random that is re-seeded once inside every DataLoader worker.

    Each worker receives a copy of the dataset, including its random state; without re-seeding, all
    workers would produce the same crops and augmentations.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self._worker: int | None = None

    def get(self) -> random.Random:
        info = get_worker_info()
        if info is not None and info.id != self._worker:
            self._rng = random.Random(info.seed ^ self.seed)
            self._worker = info.id
        return self._rng
