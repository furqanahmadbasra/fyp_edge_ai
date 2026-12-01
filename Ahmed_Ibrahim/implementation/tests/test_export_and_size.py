import copy

import numpy as np
import pytest
import torch

from ternary_diagnostic.config import ExperimentConfig
from ternary_diagnostic.export import DiagnosisEngine, export_package, load_package
from ternary_diagnostic.models import TernaryDiagnostic, TriageRecord, system_size_report
from ternary_diagnostic.pipelines.evaluation import example_batch
from ternary_diagnostic.quantization import BitLinear, freeze_ternary, parameter_precision, size_report


def test_precision_rules_and_exact_byte_count():
    model = torch.nn.Sequential(BitLinear(64, 32, bias=True), torch.nn.LayerNorm(32), torch.nn.Linear(32, 4))
    assert parameter_precision(model[0], "weight", model[0].weight) == "ternary"
    assert parameter_precision(model[0], "bias", model[0].bias) == "fp16"
    assert parameter_precision(model[2], "weight", model[2].weight) == "int8"
    total = size_report(model).total()
    expected = 64 * 32 * 0.25 + 2 * 1 + (32 + 32 + 32 + 4) * 2 + 32 * 4 * 1
    assert total.deployed_bytes == pytest.approx(expected)


def test_default_model_meets_the_size_targets():
    report = system_size_report(TernaryDiagnostic(ExperimentConfig()))
    total = report.total()
    encoders = [report.groups[name] for name in ("Audio encoder", "Chest radiograph encoder", "Clinical text encoder")]
    ternary = sum(g.counts["ternary"] for g in encoders) / sum(g.parameters for g in encoders)
    assert total.deployed_bytes / 1e6 < 4.0
    assert total.fp32_bytes / total.deployed_bytes >= 10.0
    assert ternary >= 0.90


def test_package_round_trip_matches_the_integer_model(cfg, tmp_path):
    system = TernaryDiagnostic(cfg).eval()
    info = export_package(system, cfg, tmp_path / "model.pt")
    estimate = system_size_report(system).total().deployed_bytes
    assert info["tensors"]["ternary"] > 0 and info["file_bytes"] < 4 * estimate + 400_000
    reference = copy.deepcopy(system)
    freeze_ternary(reference)
    loaded = load_package(tmp_path / "model.pt")
    batch = example_batch(cfg, batch_size=2)
    with torch.no_grad():
        assert (loaded(batch).probs - reference(batch).probs).abs().max() < 0.05
    assert all(m.frozen for m in loaded.modules() if isinstance(m, BitLinear))


def test_engine_diagnoses_any_combination(cfg, tmp_path):
    export_package(TernaryDiagnostic(cfg), cfg, tmp_path / "model.pt")
    engine = DiagnosisEngine.from_package(tmp_path / "model.pt")
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(int(2.5 * 8000)).astype(np.float32) * 0.1, 8000)
    image = (rng.random((50, 40)) * 255).astype(np.uint8)
    record = TriageRecord(age=45, sex="female", resp_rate=24, spo2=92, temperature_c=38.2, chief_complaint="cough")
    full = engine.diagnose(audio=audio, image=image, record=record)
    assert full.modalities_used == ["audio", "image", "text"]
    assert sum(full.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(full.fusion_weights.values()) == pytest.approx(1.0, abs=1e-4)
    only_text = engine.diagnose(record=record)
    assert only_text.modalities_used == ["text"] and only_text.fusion_weights == {"text": pytest.approx(1.0)}
    assert engine.diagnose(audio=audio, record=TriageRecord()).modalities_used == ["audio"]
    with pytest.raises(ValueError):
        engine.diagnose(record=TriageRecord())
