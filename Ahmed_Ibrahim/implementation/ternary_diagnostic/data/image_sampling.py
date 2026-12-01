"""Class-balanced, reproducible sub-sampling of radiograph records.

ChestX-ray14 has 112,120 images and about 60,000 of them are "No Finding". A capped sample that keeps every image of
the rare classes and fills the rest evenly is cheaper to train on and does not drown pneumonia, COPD and "other".
Sampling happens on records, before the patient-level split, so patients never straddle two splits.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence


def class_quotas(counts: dict[int, int], max_total: int) -> dict[int, int]:
    """Water-filling: every class gets an equal share; a class smaller than its share keeps all its records and the
    unused part goes to the larger classes. The quotas sum to min(max_total, total records)."""
    quotas = {label: 0 for label in counts}
    remaining = min(max_total, sum(counts.values()))
    open_labels = sorted(label for label, n in counts.items() if n > 0)
    while remaining > 0 and open_labels:
        share = max(remaining // len(open_labels), 1)
        still_open = []
        for label in open_labels:
            take = min(share, counts[label] - quotas[label], remaining)
            quotas[label] += take
            remaining -= take
            if quotas[label] < counts[label]:
                still_open.append(label)
        if not any(quotas[label] < counts[label] for label in open_labels) or share == 0:
            break
        open_labels = still_open
    return quotas


def subsample_records(records: Sequence, max_total: int, seed: int = 42) -> list:
    """At most `max_total` records, balanced over the `label` attribute; 0 or less keeps everything."""
    records = list(records)
    if max_total <= 0 or len(records) <= max_total:
        return records
    by_label: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_label[int(record.label)].append(index)
    quotas = class_quotas({label: len(items) for label, items in by_label.items()}, max_total)
    rng = random.Random(seed)
    keep: list[int] = []
    for label in sorted(by_label):
        items = sorted(by_label[label], key=lambda i: str(records[i].path))  # independent of scan order
        rng.shuffle(items)
        keep += items[:quotas[label]]
    return [records[i] for i in sorted(keep)]
