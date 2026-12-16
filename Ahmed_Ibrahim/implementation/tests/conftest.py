"""Shared fixtures. Every test runs on the CPU with tiny models and synthetic data; nothing is downloaded."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ternary_diagnostic.config import ExperimentConfig, load_config
from ternary_diagnostic.utils import set_seed


def tiny_config(output_dir: str = "runs/test") -> ExperimentConfig:
    """The same small model as configs/smoke.yaml, with a 1-second audio window."""
    cfg = load_config(None, [
        f"paths.output_dir={output_dir}",
        "quant.fp_warmup_steps=2",
        "audio.window_seconds=1.0", "audio.sinc_filters=8", "audio.sinc_kernel=51",
        "audio.cnn_channels=[8,12,16]", "audio.cnn_kernels=[[5,3],[3,3],[3,3]]", "audio.d_model=16",
        "audio.ssm_blocks=1", "audio.d_state=4", "audio.head_dim=8", "audio.chunk_size=16",
        "audio.pool_hidden=8", "audio.embed_dim=16",
        "image.image_size=32", "image.patch_size=16", "image.dim=24", "image.depth=1", "image.heads=2",
        "image.embed_dim=16",
        "text.dim=16", "text.depth=2", "text.heads=2", "text.ffn_dim=32", "text.embed_dim=16", "text.layer_ratio=2",
        "fusion.dim=16", "fusion.adapter_hidden=24", "fusion.head_hidden=16", "fusion.reliability_hidden=8",
        "train.device=cpu", "train.batch_size=4", "train.num_workers=0", "train.warmup_steps=2",
        "train.log_every=0", "train.epochs_teacher=1", "train.epochs_student=1", "train.epochs_alignment=1",
        "train.epochs_fusion=1", "train.epochs_finetune=1", "train.text_teacher_epochs=1",
        "train.pseudo_sets_per_epoch=24", "train.patience=2",
    ])
    return cfg


@pytest.fixture
def cfg(tmp_path) -> ExperimentConfig:
    set_seed(0)
    return tiny_config(str(tmp_path / "run"))


@pytest.fixture(autouse=True)
def _deterministic():
    set_seed(0)
    torch.set_num_threads(1)
    yield


def write_wav(path, signal: np.ndarray, sample_rate: int) -> None:
    from scipy.io import wavfile

    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sample_rate, (np.clip(signal, -1, 1) * 32767).astype(np.int16))


def synthetic_breath(seconds: float, sample_rate: int, seed: int, crackles: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    signal = 0.3 * np.sin(2 * np.pi * 0.3 * t) * rng.standard_normal(len(t)) * 0.5
    if crackles:
        for start in rng.integers(0, len(t) - 200, size=20):
            signal[start:start + 50] += rng.standard_normal(50) * 0.8
    return signal.astype(np.float32)


def make_icbhi(root, sample_rate: int = 4000, patients: int = 12, seconds: float = 3.0):
    """A miniature ICBHI tree: recordings, cycle annotations, diagnoses and the official split."""
    diagnoses = ["Healthy", "Pneumonia", "COPD", "URTI"]
    diag_lines, split_lines = [], []
    database = root / "ICBHI_final_database"
    for i in range(patients):
        pid = 101 + i
        diag_lines.append(f"{pid}\t{diagnoses[i % 4]}")
        for rec in range(2):
            stem = f"{pid}_{rec + 1}b1_Al_sc_Meditron"
            write_wav(database / f"{stem}.wav", synthetic_breath(seconds, sample_rate, pid * 10 + rec, i % 4 == 1),
                      sample_rate)
            cycles = [f"{s:.2f}\t{s + 0.9:.2f}\t{int(i % 4 == 1)}\t{int(i % 4 == 2 and c % 2 == 0)}"
                      for c, s in enumerate(np.arange(0.0, seconds - 1.0, 1.0))]
            (database / f"{stem}.txt").write_text("\n".join(cycles) + "\n", encoding="utf-8")
            split_lines.append(f"{stem}\t{'test' if i >= patients - 4 else 'train'}")
    (root / "ICBHI_Challenge_diagnosis.txt").write_text("\n".join(diag_lines) + "\n", encoding="utf-8")
    (root / "ICBHI_challenge_train_test.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")
    return root


def make_kermany(root, per_class: int = 8, size: int = 40):
    """A miniature paediatric radiograph tree: <split>/<NORMAL|PNEUMONIA>/<file>.jpeg."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        for label in ("NORMAL", "PNEUMONIA"):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                base = 90 if label == "NORMAL" else 150
                pixels = np.clip(rng.normal(base, 30, (size, size + 6)), 0, 255).astype(np.uint8)
                name = f"IM-{i:04d}-0001.jpeg" if label == "NORMAL" else f"person{i}_bacteria_{i}.jpeg"
                Image.fromarray(pixels).save(folder / f"{split}_{name}" if split == "test" else folder / name)
    return root


def make_mimic_ed(root, visits: int = 48):
    """Miniature MIMIC-IV-ED tables (edstays, triage, diagnosis) and a MIMIC-IV patients table."""
    import pandas as pd

    rng = np.random.default_rng(0)
    codes = [("J189", 10), ("J441", 10), ("J45909", 10), ("R0602", 10), ("486", 9), ("4912", 9)]
    complaints = ["COUGH", "SOB", "FEVER, COUGH", "DYSPNEA", "Chest pain", "wheezing", "abd pain"]
    stays, triage, diagnosis, patients = [], [], [], []
    for i in range(visits):
        subject, stay = 10_000 + i // 2, 30_000 + i
        stays.append({"subject_id": subject, "hadm_id": None, "stay_id": stay,
                      "intime": f"21{50 + i % 10}-01-01 10:00:00", "outtime": "", "gender": "F" if i % 2 else "M"})
        triage.append({"subject_id": subject, "stay_id": stay, "temperature": 98.0 + rng.normal(1.0, 1.2),
                       "heartrate": 80 + rng.normal(10, 15), "resprate": 18 + rng.normal(3, 4),
                       "o2sat": min(100, 95 + rng.normal(0, 3)), "sbp": 125 + rng.normal(0, 15), "dbp": 80,
                       "pain": 0, "acuity": 3, "chiefcomplaint": complaints[i % len(complaints)]})
        code, version = codes[i % len(codes)]
        diagnosis.append({"subject_id": subject, "stay_id": stay, "seq_num": 1, "icd_code": code,
                          "icd_version": version, "icd_title": ""})
    for subject in sorted({s["subject_id"] for s in stays}):
        patients.append({"subject_id": subject, "gender": "F", "anchor_age": 30 + subject % 50,
                         "anchor_year": 2150, "anchor_year_group": "2008 - 2010", "dod": None})
    ed = root / "ed"
    ed.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stays).to_csv(ed / "edstays.csv", index=False)
    pd.DataFrame(triage).to_csv(ed / "triage.csv", index=False)
    pd.DataFrame(diagnosis).to_csv(ed / "diagnosis.csv", index=False)
    pd.DataFrame(patients).to_csv(root / "patients.csv", index=False)
    return root
