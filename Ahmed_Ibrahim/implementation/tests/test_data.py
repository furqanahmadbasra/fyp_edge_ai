import numpy as np
import pytest
import torch

from conftest import make_icbhi, make_kermany, make_mimic_ed
from ternary_diagnostic.constants import IGNORE_INDEX, MODALITIES
from ternary_diagnostic.data import (
    ChestRadiographDataset,
    EmbeddingBank,
    LungSoundDataset,
    PseudoSetDataset,
    TriageDataset,
    build_mimic_ed_cohort,
    collate_audio,
    collate_pseudo_sets,
    drop_modalities,
    kermany_patient,
    make_cached_collate,
    parse_kauh_name,
    scan_icbhi,
    scan_kermany,
)
from ternary_diagnostic.preprocessing import (
    ImageAugment,
    apply_clahe,
    audio_quality_features,
    fit_length,
    image_quality_features,
    letterbox,
    mix_batch,
    normalize_waveform,
    resample,
    split_windows,
    window_starts,
)

# ----- preprocessing -----


def test_resampling_normalisation_and_windows():
    signal = np.sin(np.linspace(0, 200, 8000)).astype(np.float32) + 0.3
    up = resample(signal, 4000, 16000)
    assert len(up) == 32000
    norm = normalize_waveform(up)
    assert abs(norm.mean()) < 1e-3 and np.abs(norm).max() == pytest.approx(0.95, rel=1e-4)
    starts = window_starts(10_000, 4000, 0.5)
    assert starts[0] == 0 and starts[-1] == 6000 and starts[1] == 2000
    assert split_windows(norm, 16000, 0.5).shape == (3, 16000)
    assert len(fit_length(np.ones(10), 25)) == 25


def test_audio_quality_features_are_bounded():
    rng = np.random.default_rng(0)
    clipped = np.clip(rng.standard_normal(16000) * 3, -1, 1).astype(np.float32)
    features = audio_quality_features(clipped, 16000, duration_s=5.0)
    assert features.shape == (6,) and ((features >= 0) & (features <= 1)).all()
    assert features[1] > audio_quality_features(rng.standard_normal(16000).astype(np.float32) * 0.1, 16000, 5.0)[1]


def test_waveform_mixing_keeps_label_mass():
    x, y = torch.randn(6, 100), torch.eye(4)[torch.tensor([0, 1, 2, 3, 0, 1])]
    mixed, targets = mix_batch(x, y, alpha=0.4)
    assert mixed.shape == x.shape and torch.allclose(targets.sum(1), torch.ones(6))


def test_image_preprocessing_and_augmentation():
    gray = (np.random.default_rng(0).random((60, 90)) * 255).astype(np.uint8)
    boxed = letterbox(apply_clahe(gray), 32)
    assert boxed.shape == (32, 32) and boxed.dtype == np.uint8
    assert (boxed[:5] == 0).all()  # wide image: padding above and below
    features = image_quality_features(gray)
    assert features.shape == (6,) and ((features >= 0) & (features <= 1)).all()
    image = torch.randn(1, 32, 32)
    assert ImageAugment(p=1.0)(image).shape == image.shape


# ----- audio datasets -----


def test_icbhi_scan_windows_and_cycles(cfg, tmp_path):
    records = scan_icbhi(make_icbhi(tmp_path / "icbhi"))
    assert len(records) == 24 and {r.official_split for r in records} == {"train", "test"}
    assert records[0].patient_id == "icbhi_101" and len(records[0].cycles) == 2
    windows = LungSoundDataset(records, cfg.audio, "window")
    item = windows[0]
    assert item["waveform"].shape == (cfg.audio.window_samples,) and item["quality"].shape == (6,)
    assert len(windows) == len(windows.labels) == len(windows.sources())
    cycles = LungSoundDataset(records, cfg.audio, "cycle")
    assert len(cycles) == sum(len(r.cycles) for r in records)
    crackle_patient = next(i for i, (r, _) in enumerate(cycles.index) if records[r].label == 1)
    assert cycles[crackle_patient]["cycle_label"] == 1
    batch = collate_audio([windows[i] for i in range(3)])
    assert batch["waveform"].shape == (3, cfg.audio.window_samples) and batch["cycle_label"].dtype == torch.long


def test_window_cycle_label_needs_half_a_cycle_inside(cfg, tmp_path):
    records = scan_icbhi(make_icbhi(tmp_path / "icbhi"))
    dataset = LungSoundDataset(records, cfg.audio, "window")
    record = records[0]
    assert dataset._window_cycle_label(record, 0) == 0  # healthy patient, cycle 0.0-0.9 s inside the window
    empty = type(record)(record.path, record.patient_id, record.label, "kauh", record.duration)
    assert dataset._window_cycle_label(empty, 0) == IGNORE_INDEX


def test_kauh_file_names():
    info = parse_kauh_name("BP12_Asthma,I E W,P L L,70,M")
    assert info["filter"] == "B" and info["patient"] == 12 and info["diagnosis"] == "Asthma"
    assert info["age"] == "70" and info["sex"] == "M"
    assert parse_kauh_name("not a kauh file") is None


# ----- radiographs -----


def test_kermany_patients_and_dataset(cfg, tmp_path):
    assert kermany_patient("person12_virus_33") == "person12"
    assert kermany_patient("NORMAL2-IM-0587-0001") == "normal2-im-0587"
    records = scan_kermany(make_kermany(tmp_path / "kermany"))
    assert len(records) == 32 and {r.label for r in records} == {0, 1}
    dataset = ChestRadiographDataset(records, cfg.image, cache_dir=tmp_path / "cache")
    item = dataset[0]
    assert item["image"].shape == (1, cfg.image.image_size, cfg.image.image_size)
    again = ChestRadiographDataset(records, cfg.image, cache_dir=tmp_path / "cache")[0]  # from the cache
    assert torch.equal(item["image"], again["image"])


# ----- clinical records -----


def test_mimic_cohort_builder_and_dataset(tmp_path):
    root = make_mimic_ed(tmp_path / "mimic")
    frame = build_mimic_ed_cohort(root, root / "patients.csv")
    # "abd pain" visits with a non-respiratory code are excluded; the R06 code is normal with an SOB complaint
    assert len(frame) < 48 and set(frame["label"]) <= {0, 1, 2, 3}
    assert frame["age"].notna().all()
    j189 = frame[frame["icd_codes"].str.startswith("J189")]
    assert (j189["label"] == 1).all()
    dataset = TriageDataset(frame)
    item = dataset[0]
    assert item["ids"].dtype == torch.long and 0 < len(item["ids"]) <= 16
    assert item["text"].startswith("Age") and item["patient_id"].startswith("mimic_")


# ----- pseudo-sets -----


def _banks(sizes=(30, 20, 25), dims=(4, 5, 6), classes=4):
    banks = {}
    for m, n, d in zip(MODALITIES, sizes, dims):
        banks[m] = EmbeddingBank(torch.randn(n, d), torch.rand(n, 6), torch.arange(n) % classes)
    return banks


def test_pseudo_sets_are_class_consistent_and_reproducible():
    sets = PseudoSetDataset(_banks(), 200, modality_dropout=0.5, conflict_prob=0.0, seed=3)
    for i in range(200):
        item = sets[i]
        assert 1 <= len(item["members"]) <= 3
        assert all(member["label"] == item["label"] for member in item["members"].values())
    assert sets[7]["label"] == sets[7]["label"]
    first = [sets[i]["label"] for i in range(20)]
    sets.set_epoch(1)
    assert first != [sets[i]["label"] for i in range(20)]


def test_conflicting_sets_change_exactly_one_member():
    sets = PseudoSetDataset(_banks(), 100, modality_dropout=0.0, conflict_prob=1.0, seed=0)
    for i in range(100):
        item = sets[i]
        assert item["conflict"]
        assert sum(m["label"] != item["label"] for m in item["members"].values()) == 1


def test_subsets_and_missing_classes():
    banks = _banks()
    banks["image"] = EmbeddingBank(torch.randn(10, 5), torch.rand(10, 6), torch.tensor([0, 1] * 5))
    sets = PseudoSetDataset(banks, 50, subset=("audio", "image"), seed=1)
    assert sets.classes == [0, 1]
    assert all(set(sets[i]["members"]) == {"audio", "image"} for i in range(50))


def test_cached_and_raw_collation(cfg):
    collate = make_cached_collate({"audio": 4, "image": 5, "text": 6})
    sets = PseudoSetDataset(_banks(), 16, modality_dropout=0.5, seed=0)
    batch = collate([sets[i] for i in range(16)])
    assert batch.embeddings["image"].shape == (16, 5) and batch.available.shape == (16, 3)
    assert ((batch.member_labels == IGNORE_INDEX) == ~batch.available).all()

    items = [{"label": 1, "conflict": False, "members": {
        "audio": {"waveform": torch.randn(50), "quality": torch.rand(6), "label": 1},
        "text": {"ids": torch.tensor([3, 4, 5]), "quality": torch.rand(6), "label": 1}}},
        {"label": 2, "conflict": False, "members": {
            "text": {"ids": torch.tensor([7]), "quality": torch.rand(6), "label": 2}}}]
    raw = collate_pseudo_sets(items)
    assert raw.waveform.shape == (2, 50) and raw.image is None
    assert raw.ids.shape == (2, 3) and raw.mask.tolist() == [[True, True, True], [True, False, False]]
    assert raw.available.tolist() == [[True, False, True], [False, False, True]]


def test_batch_modality_dropout_keeps_one_input():
    available = torch.ones(500, 3, dtype=torch.bool)
    dropped = drop_modalities(available, 0.9, torch.Generator().manual_seed(0))
    assert dropped.any(1).all() and dropped.sum() < available.sum()


def test_dataloader_workers_draw_different_crops(cfg, tmp_path):
    records = scan_icbhi(make_icbhi(tmp_path / "icbhi", patients=4))
    dataset = LungSoundDataset(records[:1], cfg.audio, "window", train=True, seed=1)
    dataset.index = [(0, 0)] * 8
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=2, collate_fn=collate_audio)
    first, second = list(loader)  # one batch from each worker
    assert not torch.equal(first["waveform"], second["waveform"])


def test_field_dropout_hides_fields_but_keeps_the_complaint():
    import random

    from ternary_diagnostic.data import drop_fields
    from ternary_diagnostic.models.text.tokenizer import ClinicalTokenizer, TriageRecord

    tok = ClinicalTokenizer()
    full = TriageRecord(age=50, sex="F", resp_rate=22, spo2=95, temperature_c=37.0, heart_rate=90, sbp=120,
                        chief_complaint="cough")
    rng = random.Random(0)
    sizes = [len(tok.encode(drop_fields(full, 0.15, rng))) for _ in range(4000)]
    assert abs(sum(sizes) / len(sizes) - (7 * 0.85 + 1)) < 0.1
    assert drop_fields(full, 1.0, rng).chief_complaint == "cough"
    assert drop_fields(full, 0.0, rng) is full


def test_cohort_summary_reports_the_cohort(tmp_path):
    from ternary_diagnostic.data import cohort_summary

    root = make_mimic_ed(tmp_path / "mimic")
    frame = build_mimic_ed_cohort(root, root / "patients.csv")
    summary = cohort_summary(frame)
    assert summary["visits"] == len(frame) == sum(summary["label_counts"].values())
    assert "spo2" in summary["missing_or_implausible_percent"]


def test_cohort_policy_removes_label_leak_and_moves_covid():
    import pandas as pd

    from ternary_diagnostic.data import apply_cohort_policy

    frame = pd.DataFrame({
        "complaints": ["cough", "", "cough", "fever"],
        "chief_complaint": ["", "", "", ""],
        "icd_codes": ["J20:10", "J18:10", "U071:10;R05:10", "I10:10"],
        "label": [0, 1, 0, 0],
    })
    out = apply_cohort_policy(frame)
    assert list(out["label"]) == [0, 3]                  # no-complaint and non-respiratory visits are dropped; COVID -> other
    assert list(apply_cohort_policy(frame, False, False)["label"]) == [0, 1, 0, 0]
    pneumonia_with_covid = frame.assign(complaints="cough", icd_codes="J18:10;U071:10", label=1).iloc[:1]
    assert list(apply_cohort_policy(pneumonia_with_covid)["label"]) == [1]   # only 'normal' visits are relabelled
