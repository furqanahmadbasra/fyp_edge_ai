"""Patient-level, label-stratified splits that are saved once and reused by every phase and baseline."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

SPLITS = ("train", "val", "test")


def group_split(groups: Sequence[str], labels: Sequence[int], fractions: Sequence[float] = (0.7, 0.15, 0.15),
                seed: int = 42) -> dict[str, list[str]]:
    """Assigns every patient (group) to one split, stratified by the patient's most frequent label.

    Returns {split: sorted list of patient ids}.
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    per_group: dict[str, Counter] = defaultdict(Counter)
    for group, label in zip(groups, labels):
        per_group[group][label] += 1
    by_label: dict[int, list[str]] = defaultdict(list)
    for group, counts in sorted(per_group.items()):
        by_label[counts.most_common(1)[0][0]].append(group)

    rng = random.Random(seed)
    assignment: dict[str, list[str]] = {name: [] for name in SPLITS}
    for label in sorted(by_label):
        members = by_label[label]
        rng.shuffle(members)
        n = len(members)
        n_val = round(n * fractions[1])
        n_test = round(n * fractions[2])
        if n >= 3:  # every split gets at least one patient of this label when possible
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        n_train = n - n_val - n_test
        assignment["train"] += members[:n_train]
        assignment["val"] += members[n_train:n_train + n_val]
        assignment["test"] += members[n_train + n_val:]
    return {name: sorted(ids) for name, ids in assignment.items()}


def split_train_val(groups: Sequence[str], labels: Sequence[int], val_fraction: float = 0.15,
                    seed: int = 42) -> dict[str, list[str]]:
    """Splits an official training set into train/val by patient (the official test set is kept as is)."""
    parts = group_split(groups, labels, (1.0 - val_fraction, val_fraction, 0.0), seed)
    return {"train": parts["train"] + parts["test"], "val": parts["val"]}


def with_extra_train(assignment: dict[str, Sequence[str]], extra_groups: Sequence[str]) -> dict[str, set[str]]:
    """Adds groups that may only be used for training (for example extra survey years) to a split.

    Validation and test are left exactly as they were, so adding data never changes the test set. The extra
    groups must not already appear in validation or test."""
    clash = set(extra_groups) & (set(assignment["val"]) | set(assignment["test"]))
    if clash:
        raise ValueError(f"train-only groups appear in validation or test: {sorted(clash)[:5]}")
    return {"train": set(assignment["train"]) | set(extra_groups), "val": set(assignment["val"]),
            "test": set(assignment["test"])}


def assert_disjoint(assignment: dict[str, Sequence[str]]) -> None:
    names = list(assignment)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(assignment[a]) & set(assignment[b])
            if overlap:
                raise ValueError(f"patients in both {a} and {b}: {sorted(overlap)[:5]}")


def save_splits(path: str | Path, assignment: dict[str, Sequence[str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: list(v) for k, v in assignment.items()}, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select(records: Sequence, patients: Sequence[str]) -> list:
    """Records (objects with a `patient_id` attribute) whose patient is in `patients`."""
    keep = set(patients)
    return [r for r in records if r.patient_id in keep]


def patient_fraction(patient_id: str, seed: int = 42) -> float:
    """A fixed number in [0, 1) for a patient, independent of which other patients are present."""
    return int(hashlib.md5(f"{seed}:{patient_id}".encode()).hexdigest()[:8], 16) / 2 ** 32


def hash_split(patients: Sequence[str], fractions: Sequence[float] = (0.7, 0.15, 0.15),
               seed: int = 42) -> dict[str, list[str]]:
    """Assigns each patient to train / val / test from a hash of its id. A patient lands in the same split whatever
    subset of patients is given, so two pipelines that scan different image subsets agree on every patient."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    out: dict[str, list[str]] = {name: [] for name in SPLITS}
    cut_train, cut_val = fractions[0], fractions[0] + fractions[1]
    for patient in sorted(set(patients)):
        value = patient_fraction(patient, seed)
        out["train" if value < cut_train else "val" if value < cut_val else "test"].append(patient)
    return out
