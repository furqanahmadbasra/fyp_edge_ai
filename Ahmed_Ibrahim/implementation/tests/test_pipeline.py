"""End-to-end run of every phase on synthetic data with a tiny model (a few minutes on a CPU).

Bio_ClinicalBERT is replaced by a small stand-in with the same interface, so nothing is downloaded.
"""

import pytest
import torch
from torch import nn

from conftest import make_icbhi, make_kermany, make_mimic_ed, tiny_config
from ternary_diagnostic.constants import NUM_CLASSES
from ternary_diagnostic.pipelines import RunContext, run_pipeline
from ternary_diagnostic.pipelines import baselines as baselines_module
from ternary_diagnostic.pipelines import students as students_module
from ternary_diagnostic.pipelines import teachers as teachers_module
from ternary_diagnostic.pipelines.baselines import run_baselines
from ternary_diagnostic.pipelines.evaluation import evaluate_system
from ternary_diagnostic.pipelines.export import export_system


class StandInTeacher(nn.Module):
    """Bag-of-characters model with 12 layers, mimicking ClinicalBertTeacher's interface."""

    hidden_size = 24
    num_layers = 12

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(64, self.hidden_size)
        self.layers = nn.ModuleList(nn.Linear(self.hidden_size, self.hidden_size) for _ in range(self.num_layers))
        self.classifier = nn.Linear(self.hidden_size, NUM_CLASSES)
        self.register_buffer("anchor", torch.zeros(1))  # survives dynamic quantization of the linear layers

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def forward(self, texts, return_hidden: bool = False):
        counts = torch.zeros(len(texts), 64, device=self.device)
        for row, text in enumerate(texts):
            for byte in text.lower().encode():
                counts[row, byte % 64] += 1.0
        h = torch.tanh(self.embed(counts / counts.sum(1, keepdim=True).clamp_min(1.0)))
        hidden = [h]
        for layer in self.layers:
            h = torch.tanh(layer(h)) + h
            hidden.append(h)
        logits = self.classifier(h)
        return (logits, hidden) if return_hidden else logits


@pytest.fixture
def pipeline_ctx(tmp_path, monkeypatch):
    cfg = tiny_config(str(tmp_path / "run"))
    cfg.paths.icbhi_root = str(make_icbhi(tmp_path / "icbhi", patients=20))
    cfg.paths.kermany_root = str(make_kermany(tmp_path / "kermany"))
    mimic = make_mimic_ed(tmp_path / "mimic")
    cfg.paths.mimic_ed_root = str(mimic)
    cfg.paths.mimic_patients_csv = str(mimic / "patients.csv")
    for module in (teachers_module, students_module, baselines_module):
        monkeypatch.setattr(module, "build_text_teacher", lambda ctx, local_files_only=False: StandInTeacher())
    return RunContext.create(cfg)


def test_all_phases_end_to_end(pipeline_ctx):
    ctx = pipeline_ctx
    run_pipeline(ctx, ["teachers", "students", "alignment", "calibration", "fusion", "finetune"])
    for stage, names in (("teachers", ("audio", "image", "text")), ("students", ("audio", "image", "text")),
                         ("system", ("aligned", "calibrated", "fused", "final"))):
        for name in names:
            assert ctx.checkpoint(stage, name).exists(), (stage, name)
    for modality in ("audio", "image", "text"):
        assert ctx.splits_file(modality).exists()

    report = evaluate_system(ctx, latency_runs=3)
    assert len(report["subsets"]) == 7
    assert report["icbhi"] is not None and 0.0 <= report["icbhi"]["score"] <= 1.0
    assert set(report["branches"]) == {"audio", "image", "text"}
    assert report["system"]["latency_cpu_ms"]["median_ms"] > 0
    assert set(report["conflict_warning"]) == {"warning_rate_consistent", "warning_rate_conflicting"}

    exported = export_system(ctx)
    assert exported["max_probability_difference"] < 0.05

    results = run_baselines(ctx)
    assert set(results) == {"ptq_int8", "logmel_resnet18", "cnn", "tabular", "concat_zero_imputation"}
    assert len(results["concat_zero_imputation"]["subsets"]) == 7
    assert ctx.report("baselines").exists()
