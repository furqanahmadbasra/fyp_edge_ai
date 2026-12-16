"""System-level checks of SRS requirements: command line (FR-14), empty request (FR-01), offline operation (NFR-07),
no stored patient data (NFR-08) and the decision-support disclaimer (NFR-09)."""

import builtins
import io
import json
import socket

import numpy as np
import pytest
from PIL import Image

from conftest import write_wav
from ternary_diagnostic.app.gradio_app import DISCLAIMER
from ternary_diagnostic.cli import main as cli_main
from ternary_diagnostic.export import DiagnosisEngine, export_package
from ternary_diagnostic.models import TernaryDiagnostic
from ternary_diagnostic.models.text.tokenizer import TriageRecord


@pytest.fixture
def package(cfg, tmp_path):
    path = tmp_path / "model.pt"
    export_package(TernaryDiagnostic(cfg), cfg, path)
    return path


@pytest.fixture
def patient_files(tmp_path):
    rng = np.random.default_rng(1)
    wav = tmp_path / "patient.wav"
    write_wav(wav, rng.standard_normal(8000 * 3).astype(np.float32) * 0.1, 8000)
    png = tmp_path / "cxr.png"
    Image.fromarray((rng.random((60, 48)) * 255).astype(np.uint8)).save(png)
    return wav, png


def test_cli_diagnose_prints_a_complete_report(package, patient_files, capsys):
    wav, png = patient_files
    cli_main(["diagnose", "--package", str(package), "--audio", str(wav), "--image", str(png), "--age", "67",
              "--sex", "male", "--resp-rate", "26", "--spo2", "91", "--temperature", "38.4", "--complaint", "cough, SOB"])
    report = json.loads(capsys.readouterr().out)
    assert {"prediction", "confidence", "probabilities", "modalities_used", "branch_probabilities", "fusion_weights",
            "conflict_warning", "latency_ms"} <= set(report)
    assert report["modalities_used"] == ["audio", "image", "text"]
    assert sum(report["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert list(report["probabilities"]) == ["normal", "pneumonia", "copd", "other_respiratory"]


def test_cli_rejects_a_request_without_inputs(package):
    with pytest.raises(ValueError, match="at least one input"):
        cli_main(["diagnose", "--package", str(package)])


def test_inference_makes_no_network_connection(package, patient_files, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted during inference")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    wav, png = patient_files
    engine = DiagnosisEngine.from_package(package)
    result = engine.diagnose(audio=str(wav), image=str(png), record=TriageRecord(age=50, spo2=93, chief_complaint="cough"))
    assert result.modalities_used == ["audio", "image", "text"]


def test_inference_writes_no_files(package, patient_files, tmp_path, monkeypatch):
    engine = DiagnosisEngine.from_package(package)
    wav, png = patient_files
    before = sorted(p.name for p in tmp_path.rglob("*"))
    writes = []
    real_open, real_io_open = builtins.open, io.open

    def watch(open_fn):
        def opener(file, mode="r", *args, **kwargs):
            if any(flag in str(mode) for flag in "wax+"):
                writes.append(str(file))
            return open_fn(file, mode, *args, **kwargs)
        return opener
    monkeypatch.setattr(builtins, "open", watch(real_open))
    monkeypatch.setattr(io, "open", watch(real_io_open))
    engine.diagnose(audio=str(wav), image=str(png), record=TriageRecord(age=50, resp_rate=24))
    assert writes == [] and sorted(p.name for p in tmp_path.rglob("*")) == before


def test_interface_carries_the_decision_support_disclaimer():
    text = DISCLAIMER.lower()
    assert "decision support" in text and "reviewed by a health worker" in text and "does not prescribe treatment" in text


def test_mvs_package_averages_three_trained_branches(cfg, tmp_path):
    import importlib.util
    from pathlib import Path

    import torch

    from ternary_diagnostic.config import config_to_dict
    from ternary_diagnostic.models.unimodal import build_unimodal

    paths = {}
    for modality in ("audio", "image", "text"):
        model = build_unimodal(modality, cfg)
        paths[modality] = tmp_path / f"{modality}.pt"
        torch.save({"model": model.state_dict(), "config": config_to_dict(cfg)}, paths[modality])
    tool = Path(__file__).resolve().parents[1] / "tools" / "build_mvs_package.py"
    spec = importlib.util.spec_from_file_location("build_mvs_package", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "mvs.pt"
    module.main(["--audio", str(paths["audio"]), "--image", str(paths["image"]), "--text", str(paths["text"]),
                 "--out", str(out)])
    engine = DiagnosisEngine.from_package(out)
    rng = np.random.default_rng(0)
    result = engine.diagnose(audio=(rng.standard_normal(8000 * 3).astype(np.float32) * 0.1, 8000),
                             image=(rng.random((50, 40)) * 255).astype(np.uint8),
                             record=TriageRecord(age=40, resp_rate=22, chief_complaint="cough"))
    assert all(w == pytest.approx(1 / 3, abs=1e-4) for w in result.fusion_weights.values())
    with pytest.raises(ValueError, match="missing"):
        module.assemble({"audio": paths["audio"], "text": paths["text"]})
