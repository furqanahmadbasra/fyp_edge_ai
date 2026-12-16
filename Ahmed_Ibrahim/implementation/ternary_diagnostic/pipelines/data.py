"""M0: dataset scanning, patient-level splits (created once, then reused) and data loaders."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from ..config import TrainConfig
from ..constants import MODALITIES
from ..data import (
    COLLATE_FUNCTIONS,
    ProcessedChunkDataset,
    scan_audio_chunks,
    ChestRadiographDataset,
    LungSoundDataset,
    TriageDataset,
    assert_disjoint,
    build_mimic_ed_cohort,
    apply_cohort_policy,
    build_nhamcs_cohort,
    cohort_summary,
    class_balanced_sampler,
    patient_balanced_sampler,
    group_split,
    hash_split,
    load_cohort,
    load_splits,
    save_splits,
    scan_chestxray14,
    scan_icbhi,
    scan_kauh,
    scan_kermany,
    select,
    split_train_val,
    subsample_records,
    with_extra_train,
)
from ..models.text.tokenizer import ClinicalTokenizer
from ..preprocessing import AudioAugment, ImageAugment
from ..utils import save_json
from .context import RunContext

SPLIT_NAMES = ("train", "val", "test")


def configured_modalities(ctx: RunContext) -> tuple[str, ...]:
    """Modalities whose data paths are set, so the pipeline can also run with one or two datasets."""
    paths = ctx.cfg.paths
    present = {
        "audio": bool(paths.icbhi_root or paths.kauh_root or paths.audio_chunks_csv),
        "image": bool(paths.cxr14_root or paths.kermany_root),
        "text": bool(paths.cohort_csv or paths.mimic_ed_root or paths.nhamcs_root),
    }
    return tuple(m for m in MODALITIES if present[m])


def _merge(*assignments: dict[str, list[str]]) -> dict[str, list[str]]:
    merged = {name: [] for name in SPLIT_NAMES}
    for assignment in assignments:
        for name in SPLIT_NAMES:
            merged[name] += assignment.get(name, [])
    return {name: sorted(set(ids)) for name, ids in merged.items()}


def _official_test_split(records: list, seed: int) -> dict[str, list[str]]:
    """Keeps the official test set; patients with any official test sample go to test, the official
    training patients are split into train and validation by patient."""
    if not any(r.official_split == "test" for r in records):
        return group_split([r.patient_id for r in records], [r.label for r in records], seed=seed)
    test = {r.patient_id for r in records if r.official_split == "test"}
    pool = [r for r in records if r.patient_id not in test]
    parts = split_train_val([r.patient_id for r in pool], [r.label for r in pool], 0.15, seed)
    return {"train": parts["train"], "val": parts["val"], "test": sorted(test)}


def _load_or_create(ctx: RunContext, modality: str, create: Callable[[], dict[str, list[str]]]) -> dict[str, list[str]]:
    path = ctx.splits_file(modality)
    if path.exists():
        return load_splits(path)
    assignment = create()
    assert_disjoint(assignment)
    save_splits(path, assignment)
    ctx.logger.info("%s split saved to %s (%s)", modality, path,
                    ", ".join(f"{k}: {len(v)} patients" for k, v in assignment.items()))
    return assignment


def chunk_records(ctx: RunContext) -> dict[str, list]:
    """Preprocessed chunks: patients keep the split of the metadata file unless a split file already exists (cross-validation
    writes one per fold)."""
    paths = ctx.cfg.paths
    records = scan_audio_chunks(paths.audio_chunks_csv, paths.audio_chunks_dir or Path(paths.audio_chunks_csv).parent)

    def create():
        named = {"train": "train", "validation": "val", "test": "test"}
        owner: dict[str, str] = {}
        for r in records:
            owner.setdefault(r.patient_id, named.get(r.split, "train"))
        out = {name: [] for name in SPLIT_NAMES}
        for patient, split in owner.items():
            out[split].append(patient)
        return {k: sorted(v) for k, v in out.items()}

    assignment = _load_or_create(ctx, "audio", create)
    return {name: select(records, assignment[name]) for name in SPLIT_NAMES}


def audio_records(ctx: RunContext) -> dict[str, list]:
    paths, seed = ctx.cfg.paths, ctx.cfg.train.seed
    icbhi = scan_icbhi(paths.icbhi_root) if paths.icbhi_root else []
    kauh = scan_kauh(paths.kauh_root) if paths.kauh_root else []
    if not icbhi and not kauh:
        raise ValueError("set paths.icbhi_root and/or paths.kauh_root")
    test_patients = {r.patient_id for r in icbhi if r.official_split == "test"}
    moved = sum(r.official_split == "train" and r.patient_id in test_patients for r in icbhi)
    if moved:
        ctx.logger.warning("%d official ICBHI training recordings belong to test patients and are kept in test",
                           moved)

    def create():
        parts = []
        if icbhi:
            parts.append(_official_test_split(icbhi, seed))
        if kauh:
            parts.append(group_split([r.patient_id for r in kauh], [r.label for r in kauh], seed=seed))
        return _merge(*parts)

    assignment = _load_or_create(ctx, "audio", create)
    return {name: select(icbhi + kauh, assignment[name]) for name in SPLIT_NAMES}


def cxr14_assignment(records: list, seed: int) -> dict[str, list[str]]:
    """ChestX-ray14 patients -> split: the official test patients stay in test; the others go to train or validation by a
    hash of the patient id (85/15). The hash does not depend on which images were scanned, so the 4-class pipeline and the
    14-finding pre-training put every patient in the same split and no pre-training patient reaches a test set."""
    patients = sorted({r.patient_id for r in records})
    test = sorted({r.patient_id for r in records if r.official_split == "test"})
    if test:
        rest = [p for p in patients if p not in set(test)]
        parts = hash_split(rest, (0.85, 0.15, 0.0), seed)
        return {"train": parts["train"], "val": parts["val"], "test": test}
    return hash_split(patients, (0.7, 0.15, 0.15), seed)


def image_records(ctx: RunContext) -> dict[str, list]:
    paths, seed = ctx.cfg.paths, ctx.cfg.train.seed
    cxr14 = scan_chestxray14(paths.cxr14_root) if paths.cxr14_root else []
    kermany = scan_kermany(paths.kermany_root) if paths.kermany_root else []
    # Optional class-balanced caps (before the split, so patients stay in one split). Prevalences are then not natural.
    cxr14 = subsample_records(cxr14, ctx.cfg.image.cxr14_max_images, seed)
    kermany = subsample_records(kermany, ctx.cfg.image.kermany_max_images, seed)
    if not cxr14 and not kermany:
        raise ValueError("set paths.cxr14_root and/or paths.kermany_root")

    def create():
        parts = []
        if cxr14:
            parts.append(cxr14_assignment(cxr14, seed))
        if kermany:  # re-split by patient: the distributed folders are not guaranteed to be patient-disjoint
            parts.append(group_split([r.patient_id for r in kermany], [r.label for r in kermany], seed=seed))
        return _merge(*parts)

    assignment = _load_or_create(ctx, "image", create)
    return {name: select(cxr14 + kermany, assignment[name]) for name in SPLIT_NAMES}


def cohort_frame(ctx: RunContext):
    paths = ctx.cfg.paths
    cohort = Path(paths.cohort_csv) if paths.cohort_csv else ctx.root / "data" / "mimic_ed_cohort.csv"
    if not cohort.exists():
        if not (paths.mimic_ed_root or paths.nhamcs_root):
            raise ValueError("set paths.cohort_csv, paths.mimic_ed_root or paths.nhamcs_root")
        import pandas as pd

        parts = []
        if paths.mimic_ed_root:
            parts.append(build_mimic_ed_cohort(paths.mimic_ed_root, paths.mimic_patients_csv or None))
        if paths.nhamcs_root:
            parts.append(build_nhamcs_cohort(paths.nhamcs_root))
        frame = pd.concat(parts, ignore_index=True)
        cohort.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cohort, index=False)
        ctx.logger.info("text cohort: %d visits written to %s", len(frame), cohort)
    frame = load_cohort(cohort)
    text = ctx.cfg.text
    before = len(frame)
    frame = apply_cohort_policy(frame, text.require_respiratory_complaint, text.covid_as_other)
    if len(frame) != before or text.covid_as_other:
        ctx.logger.info("cohort policy: %d -> %d visits (respiratory complaint required: %s, COVID as other: %s)",
                        before, len(frame), text.require_respiratory_complaint, text.covid_as_other)
    report = ctx.report("text_cohort")
    if not report.exists():  # cohort statistics for the report (Section 5.5 promises them)
        save_json(report, cohort_summary(frame))
    return frame


def text_frames(ctx: RunContext) -> dict:
    frame = cohort_frame(ctx)
    # Split unit: the patient (MIMIC) or the emergency department and year (NHAMCS, where patients
    # cannot be linked across visits).
    groups = frame["patient_id"].astype(str)
    # Years in `text.extra_train_years` only add training rows. Validation and test are split from the other
    # years, so adding data never changes the test set and results stay comparable.
    extra = frame["year"].isin(set(ctx.cfg.text.extra_train_years)) if "year" in frame else groups.str.len() < 0
    core = ~extra
    assignment = _load_or_create(
        ctx, "text", lambda: group_split(groups[core].tolist(), frame.loc[core, "label"].tolist(),
                                         seed=ctx.cfg.train.seed))
    members = with_extra_train(assignment, groups[extra])
    ctx.logger.info("text rows: %s", ", ".join(f"{k} {int(groups.isin(v).sum())}" for k, v in members.items()))
    return {name: frame[groups.isin(members[name])].reset_index(drop=True) for name in SPLIT_NAMES}


def build_datasets(modality: str, ctx: RunContext) -> dict[str, Dataset]:
    """Returns train (augmented), train_eval (same samples, no augmentation), val and test datasets.

    Audio additionally provides `icbhi_cycles`: every annotated cycle of the official ICBHI test set.
    """
    cfg, seed = ctx.cfg, ctx.cfg.train.seed
    if modality == "audio" and cfg.paths.audio_chunks_csv:
        records = chunk_records(ctx)
        augment = AudioAugment(cfg.audio.sample_rate)
        return {
            "train": ProcessedChunkDataset(records["train"], cfg.audio, train=True, augment=augment, seed=seed),
            "train_eval": ProcessedChunkDataset(records["train"], cfg.audio),
            "val": ProcessedChunkDataset(records["val"], cfg.audio),
            "test": ProcessedChunkDataset(records["test"], cfg.audio),
        }
    if modality == "audio":
        records = audio_records(ctx)
        augment = AudioAugment(cfg.audio.sample_rate)
        out = {
            "train": LungSoundDataset(records["train"], cfg.audio, "window", train=True, augment=augment, seed=seed),
            "train_eval": LungSoundDataset(records["train"], cfg.audio, "window"),
            "val": LungSoundDataset(records["val"], cfg.audio, "window"),
            "test": LungSoundDataset(records["test"], cfg.audio, "window"),
        }
        official = [r for r in records["test"] if r.source == "icbhi" and r.official_split == "test" and r.cycles]
        if official:
            out["icbhi_cycles"] = LungSoundDataset(official, cfg.audio, "cycle")
        return out
    if modality == "image":
        records = image_records(ctx)
        cache = ctx.cache_dir("images")
        return {
            "train": ChestRadiographDataset(records["train"], cfg.image, train=True, augment=ImageAugment(),
                                            cache_dir=cache, seed=seed),
            "train_eval": ChestRadiographDataset(records["train"], cfg.image, cache_dir=cache),
            "val": ChestRadiographDataset(records["val"], cfg.image, cache_dir=cache),
            "test": ChestRadiographDataset(records["test"], cfg.image, cache_dir=cache),
        }
    if modality == "text":
        frames = text_frames(ctx)
        tokenizer = ClinicalTokenizer(cfg.text.max_tokens, cfg.text.token_scheme)
        if tokenizer.vocab_size != cfg.text.vocab_size:
            raise ValueError(f"token_scheme={cfg.text.token_scheme!r} has {tokenizer.vocab_size} tokens, but "
                             f"text.vocab_size is {cfg.text.vocab_size}; set text.vocab_size={tokenizer.vocab_size}")
        return {"train": TriageDataset(frames["train"], tokenizer, True, cfg.text.field_dropout, seed),
                "train_eval": TriageDataset(frames["train"], tokenizer),
                "val": TriageDataset(frames["val"], tokenizer), "test": TriageDataset(frames["test"], tokenizer)}
    raise ValueError(f"unknown modality {modality!r}")


def make_loader(dataset: Dataset, modality: str | None, train_cfg: TrainConfig, train: bool,
                collate_fn: Callable | None = None, batch_size: int | None = None,
                pin_memory: bool = False, balanced: bool | None = None) -> DataLoader:
    batch_size = batch_size or train_cfg.batch_size
    balanced = train_cfg.balanced_sampling if balanced is None else balanced
    sampler = None
    if train and balanced and hasattr(dataset, "labels"):
        if modality == "audio" and hasattr(dataset, "patient_ids"):  # a long recording must not outweigh a short one
            sampler = patient_balanced_sampler(dataset.labels, dataset.patient_ids(), seed=train_cfg.seed)
        else:
            sampler = class_balanced_sampler(dataset.labels, seed=train_cfg.seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train and sampler is None, sampler=sampler,
        num_workers=train_cfg.num_workers, collate_fn=collate_fn or COLLATE_FUNCTIONS[modality],
        pin_memory=pin_memory, drop_last=train and len(dataset) > batch_size,
        persistent_workers=train_cfg.num_workers > 0,
    )
