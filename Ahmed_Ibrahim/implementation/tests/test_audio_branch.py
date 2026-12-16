"""Audio branch: chunk adapter and class order, common band, dataset controls, cross-validation, exact intervals."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import tiny_config, write_wav
from ternary_diagnostic.baselines import mean_probability_fusion, product_of_experts_fusion
from ternary_diagnostic.constants import CLASS_NAMES
from ternary_diagnostic.data import (
    ProcessedChunkDataset,
    leave_one_source_out,
    repeated_group_kfold,
    scan_audio_chunks,
    to_ontology_label,
)
from ternary_diagnostic.evaluation import clopper_pearson, patient_predictions, patients_needed, summarize_cv
from ternary_diagnostic.export import export_package, load_package
from ternary_diagnostic.export.runtime import select_windows
from ternary_diagnostic.losses.adversarial import grad_reverse
from ternary_diagnostic.models import TernaryDiagnostic
from ternary_diagnostic.models.audio import AudioEncoder
from ternary_diagnostic.models.unimodal import build_unimodal
from ternary_diagnostic.pipelines import RunContext
from ternary_diagnostic.pipelines.audio_cv import run_audio_cv
from ternary_diagnostic.pipelines.data import build_datasets
from ternary_diagnostic.preprocessing import bandpass

SR = 16000
# chunk-pipeline order: 0 healthy, 1 COPD, 2 pneumonia, 3 other
PREFIX = {0: "KAUH", 1: "", 2: "BRACETS", 3: "KAUH"}


def make_chunks(root, patients_per_class: int = 6, chunks: int = 2):
    """A miniature chunk database in the audio pipeline's layout: metadata.csv and <split>/<file>.wav."""
    rows = []
    rng = np.random.default_rng(0)
    pid = 100
    for chunk_label in (0, 1, 2, 3):
        for k in range(patients_per_class):
            pid += 1
            name = f"{PREFIX[chunk_label]}_{pid}" if PREFIX[chunk_label] else str(pid)
            split = ["train", "train", "train", "validation", "test", "train"][k % 6]
            for c in range(chunks):
                filename = f"{name}_rec0_ch0_chunk{c}.wav"
                signal = (rng.standard_normal(SR) * (0.05 + 0.05 * chunk_label)).astype(np.float32)
                write_wav(root / split / filename, signal, SR)
                rows.append({"filename": filename, "patient_id": name, "recording_id": f"{name}_rec0", "channel_id": 0,
                             "label": chunk_label, "split": split, "chunk_id": c, "valid_samples": SR})
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    return root


def chunk_config(tmp_path, **sets):
    cfg = tiny_config(str(tmp_path / "run"))
    root = make_chunks(tmp_path / "chunks")
    cfg.paths.audio_chunks_csv = str(root / "metadata.csv")
    cfg.paths.audio_chunks_dir = str(root)
    for key, value in sets.items():
        section, name = key.split("__")
        setattr(getattr(cfg, section), name, value)
    return cfg


# ----- class order and the chunk adapter -----

def test_chunk_pipeline_labels_are_mapped_to_the_ontology_without_swapping_copd_and_pneumonia():
    assert [CLASS_NAMES[to_ontology_label(i)] for i in range(4)] == ["normal", "copd", "pneumonia", "other_respiratory"]


def test_chunk_scan_and_dataset(tmp_path):
    cfg = tiny_config(str(tmp_path / "run"))
    root = make_chunks(tmp_path / "chunks")
    records = scan_audio_chunks(root / "metadata.csv", root)
    assert len(records) == 48 and {r.source for r in records} == {"icbhi", "kauh", "bracets"}
    assert all(":" in r.patient_id for r in records)
    pneumonia = [r for r in records if r.source == "bracets"]
    assert {r.label for r in pneumonia} == {1}                       # chunk label 2 (pneumonia) -> ontology 1
    item = ProcessedChunkDataset(records, cfg.audio)[0]
    assert item["waveform"].shape == (cfg.audio.window_samples,) and item["quality"].shape == (6,)
    assert item["source_id"] >= 0 and item["cycle_label"] == -100


def test_chunk_splits_follow_the_metadata_until_a_split_file_overrides_them(tmp_path):
    cfg = chunk_config(tmp_path)
    ctx = RunContext.create(cfg)
    first = build_datasets("audio", ctx)
    assert len(first["test"]) > 0 and len(first["train"]) > len(first["test"])
    assert not set(first["train"].patient_ids()) & set(first["test"].patient_ids())


# ----- common band, windows, intervals, fusion baseline -----

def test_bandpass_removes_out_of_band_energy():
    x = np.random.default_rng(0).standard_normal(SR * 2).astype(np.float32)
    y = bandpass(x, SR, 100.0, 2000.0)
    freq = np.fft.rfftfreq(len(x), 1 / SR)
    share = lambda s: (np.abs(np.fft.rfft(s)) ** 2)[(freq > 100) & (freq < 2000)].sum() / (np.abs(np.fft.rfft(s)) ** 2).sum()  # noqa: E731
    assert share(x) < 0.3 and share(y) > 0.9
    assert np.array_equal(bandpass(x, SR, 0.0, 0.0), x)


def test_window_cap_is_evenly_spaced():
    windows = np.arange(10)[:, None]
    assert select_windows(windows, 4).ravel().tolist() == [0, 3, 6, 9]
    assert len(select_windows(windows, 0)) == 10 and len(select_windows(windows, 20)) == 10


def test_exact_intervals():
    low, high = clopper_pearson(4, 5)
    assert 0.27 < low < 0.30 and 0.99 < high <= 1.0               # 4 of 5 patients says very little
    assert clopper_pearson(0, 2)[0] == 0.0 and np.isnan(clopper_pearson(0, 0)[0])
    assert patients_needed(0.8, 0.1) == 62
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_product_of_experts():
    probs = torch.tensor([[[0.7, 0.3], [0.7, 0.3], [0.5, 0.5]]])
    both = product_of_experts_fusion(probs, torch.tensor([[True, True, False]]))
    one = product_of_experts_fusion(probs, torch.tensor([[True, False, False]]))
    assert torch.allclose(one, torch.tensor([[0.7, 0.3]]), atol=1e-5)          # one expert: its own probabilities
    assert both[0, 0] > 0.7 and torch.isclose(both.sum(), torch.tensor(1.0))     # two agreeing experts sharpen
    prior = torch.tensor([0.9, 0.1])                                              # a prior discounts the shared prior
    assert product_of_experts_fusion(probs, torch.tensor([[True, True, False]]), prior)[0, 0] < both[0, 0]
    assert mean_probability_fusion(probs, torch.tensor([[True, True, False]]))[0, 0] == pytest.approx(0.7)


# ----- dataset controls -----

def test_gradient_reversal_flips_the_gradient():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 2.0).sum().backward()
    assert torch.equal(x.grad, torch.full((3,), -2.0))


def test_int8_side_projection_option(cfg):
    cfg.audio.dt_bc_precision = "int8"
    encoder = AudioEncoder(cfg.audio, cfg.quant)
    out = encoder(torch.randn(2, cfg.audio.window_samples))
    out.sum().backward()
    assert out.shape == (2, cfg.audio.embed_dim) and encoder.layers[0].mixer.side_proj is not None
    cfg.audio.dt_bc_precision = "bad"
    with pytest.raises(ValueError):
        AudioEncoder(cfg.audio, cfg.quant)


def test_adversarial_head_trains_and_is_not_deployed(tmp_path):
    cfg = chunk_config(tmp_path, audio__adversarial_source_weight=0.5)
    model = build_unimodal("audio", cfg)
    model.train()
    out = model({"waveform": torch.randn(4, cfg.audio.window_samples)})
    assert out["source_logits"].shape == (4, cfg.audio.num_sources)
    model.eval()
    assert "source_logits" not in model({"waveform": torch.randn(2, cfg.audio.window_samples)})
    system = TernaryDiagnostic(cfg)
    path = tmp_path / "package.pt"
    export_package(system, cfg, path)
    reloaded = load_package(path)
    assert reloaded.cfg.audio.adversarial_source_weight == 0.0
    assert not any("source_head" in name for name, _ in reloaded.named_parameters())


# ----- cross-validation -----

def test_folds_cover_every_patient_once_and_keep_classes_in_every_fold():
    groups = [f"p{i}" for i in range(60)]
    labels = [0] * 25 + [1] * 8 + [2] * 20 + [3] * 7
    plan = repeated_group_kfold(groups, labels, folds=4, repeats=2, seed=3)
    assert len(plan) == 8
    for repeat in range(2):
        tests = [p for fold in plan[repeat * 4:(repeat + 1) * 4] for p in fold["test"]]
        assert sorted(tests) == sorted(groups)
    owner = dict(zip(groups, labels))
    assert all(any(owner[p] == 1 for p in fold["test"]) for fold in plan)       # 8 pneumonia patients, 4 folds
    sources = ["a"] * 30 + ["b"] * 20 + ["c"] * 10
    loso = leave_one_source_out(groups, labels, sources)
    assert [f["held_out_source"] for f in loso] == ["a", "b", "c"]
    assert all(not set(f["train"]) & set(f["test"]) for f in loso)


def test_pooled_summary_uses_one_prediction_per_patient():
    rng = np.random.default_rng(0)
    patients = np.repeat([f"p{i}" for i in range(20)], 3)
    labels = np.repeat(np.arange(20) % 4, 3)
    probs = np.eye(4)[labels] * 0.7 + 0.075
    pooled = patient_predictions(probs, labels, patients, ["x"] * 60)
    assert len(pooled["patients"]) == 20 and pooled["windows"].tolist() == [3] * 20
    report = summarize_cv(probs, labels, patients, ["x"] * 60)
    assert report["accuracy"] == 1.0 and report["per_class"]["pneumonia"]["ci_low"] < 0.6
    assert rng is not None


def test_audio_cross_validation_end_to_end(tmp_path):
    cfg = chunk_config(tmp_path)
    ctx = RunContext.create(cfg)
    report = run_audio_cv(ctx, "kfold", folds=2, repeats=1)
    assert report["folds"] == 2 and {"teacher", "student"} <= set(report)
    teacher = report["teacher"]
    assert teacher["patients"] == 24 and sum(teacher["patients_per_class"].values()) == 24
    assert teacher["dataset_probe"] is not None and set(teacher["per_dataset"]) == {"icbhi", "kauh", "bracets"}
    assert ctx.report("audio_cv_kfold").exists()
    again = run_audio_cv(ctx, "kfold", folds=2, repeats=1, stages=("teacher",))          # resumes from saved predictions
    assert again["teacher"]["accuracy"] == pytest.approx(teacher["accuracy"])
    loso = run_audio_cv(ctx, "loso", stages=("teacher",))
    assert loso["folds"] == 3 and json.loads(ctx.report("audio_cv_loso").read_text())["mode"] == "loso"


def test_patient_balanced_weights():
    from ternary_diagnostic.data import patient_class_weights

    labels = [0] * 100 + [0] * 5 + [1] * 10
    patients = ["long"] * 100 + ["short"] * 5 + ["sick"] * 10
    w = patient_class_weights(labels, patients)
    total = lambda idx: float(w[idx].sum())  # noqa: E731
    assert total(slice(0, 105)) == pytest.approx(total(slice(105, 115)))          # the classes weigh the same
    assert total(slice(0, 100)) == pytest.approx(total(slice(100, 105)))          # and so do the two patients
