"""Repeated, label-stratified, patient-grouped cross-validation folds.

A single split of ~150 patients leaves a test set of about 24 patients with 2 pneumonia patients: every number on it is
close to meaningless. Cross-validation over patients tests every patient once per repeat, so the pooled out-of-fold
predictions cover all of them. All recordings (and windows) of a patient stay in one fold, so no patient is seen in
training and testing.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence

from .splits import assert_disjoint, split_train_val


def patient_labels(groups: Sequence[str], labels: Sequence[int]) -> dict[str, int]:
    """One label per patient (the most frequent one)."""
    per: dict[str, Counter] = defaultdict(Counter)
    for group, label in zip(groups, labels):
        per[group][int(label)] += 1
    return {g: c.most_common(1)[0][0] for g, c in sorted(per.items())}


def leave_one_source_out(groups: Sequence[str], labels: Sequence[int], sources: Sequence[str],
                         val_fraction: float = 0.15, seed: int = 42) -> list[dict[str, list[str]]]:
    """One fold per dataset: every patient of that dataset is the test set, the others train and validate. This is the
    honest test of whether the model learned the disease or the dataset: it must work on a dataset it has never seen."""
    owner = patient_labels(groups, labels)
    source_of: dict[str, str] = {}
    for group, source in zip(groups, sources):
        source_of.setdefault(group, str(source))
    out = []
    for source in sorted(set(source_of.values())):
        test = sorted(p for p in owner if source_of[p] == source)
        held_out = set(test)
        rest = [p for p in owner if p not in held_out]
        if not rest or not test:
            continue
        parts = split_train_val(rest, [owner[p] for p in rest], val_fraction, seed)
        assignment = {"train": sorted(parts["train"]), "val": sorted(parts["val"]), "test": test}
        assert_disjoint(assignment)
        out.append({**assignment, "held_out_source": source})
    return out


def repeated_group_kfold(groups: Sequence[str], labels: Sequence[int], folds: int = 5, repeats: int = 1,
                         val_fraction: float = 0.15, seed: int = 42) -> list[dict[str, list[str]]]:
    """`repeats * folds` train / val / test assignments. Within a repeat the test folds partition the patients; patients
    of each label are dealt round-robin, so even a class of 11 patients appears in nearly every fold."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    owner = patient_labels(groups, labels)
    by_label: dict[int, list[str]] = defaultdict(list)
    for patient, label in owner.items():
        by_label[label].append(patient)
    out = []
    for repeat in range(repeats):
        rng = random.Random(seed * 1009 + repeat)
        buckets: list[list[str]] = [[] for _ in range(folds)]
        offset = 0
        for label in sorted(by_label):
            members = sorted(by_label[label])
            rng.shuffle(members)
            for i, patient in enumerate(members):
                buckets[(offset + i) % folds].append(patient)
            offset += len(members) % folds  # the next class starts where this one stopped, to balance fold sizes
        for fold in range(folds):
            test = sorted(buckets[fold])
            held_out = set(test)
            rest = [p for p in owner if p not in held_out]
            parts = split_train_val(rest, [owner[p] for p in rest], val_fraction, seed + 100 * repeat + fold)
            assignment = {"train": sorted(parts["train"]), "val": sorted(parts["val"]), "test": test}
            assert_disjoint(assignment)
            out.append(assignment)
    return out
