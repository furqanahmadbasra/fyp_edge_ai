"""Interface-test package: the trained text student plus the untrained reference audio and radiograph encoders.

    python tools/build_demo_package.py <text student .pt> <out .pt> [selective_text.json] [target coverage]

Equal reliability (averaging), as in tools/build_mvs_package.py. Only for the interface test (TC-S01) and the
screenshots; audio and radiograph outputs of this package carry no clinical meaning.

Referral threshold: read from the selective-prediction report of the text run (default
runs_clean_2026_12_13/results/s_v2_nolayer/reports/selective_text.json), at the target coverage (default 0.8). That
threshold was chosen on the text validation split. With equal reliability and beta 0, a text-only diagnosis returns
exactly the text student's probabilities, so the threshold applies to text-only use; for other input combinations
it is not validated.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ternary_diagnostic.config import ExperimentConfig, config_from_dict  # noqa: E402
from ternary_diagnostic.export import DiagnosisEngine, export_package  # noqa: E402
from ternary_diagnostic.models import TernaryDiagnostic  # noqa: E402
from ternary_diagnostic.utils import load_checkpoint  # noqa: E402

torch.manual_seed(0)
ckpt = load_checkpoint(sys.argv[1])
branch_cfg = config_from_dict(ckpt["config"])
cfg = ExperimentConfig()
cfg.text = branch_cfg.text
cfg.quant = branch_cfg.quant
cfg.fusion = branch_cfg.fusion
cfg.audio.max_windows = 2
cfg.audio.adversarial_source_weight = 0.0
system = TernaryDiagnostic(cfg)
state = {k: v for k, v in ckpt["model"].items() if not k.startswith("source_head.")}
system.branches["text"].load_state_dict(state)
with torch.no_grad():
    for head in system.reliability.values():
        head.net[-1].weight.zero_()
        head.net[-1].bias.zero_()
    system.fusion.set_beta(0.0)

report = Path(sys.argv[3]) if len(sys.argv) > 3 else (
    ROOT.parent / "runs_clean_2026_12_13" / "results" / "s_v2_nolayer" / "reports" / "selective_text.json")
coverage = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
rows = [r for r in json.loads(report.read_text(encoding="utf-8"))["rows"]
        if r["target_coverage"] == coverage and r["threshold"] is not None]
if len(rows) != 1:
    raise SystemExit(f"{report} has no threshold for target coverage {coverage}")
cfg.runtime.refer_below = float(rows[0]["threshold"])
cfg.runtime.refer_below_source = f"chosen on the text validation split for {coverage:.0%} coverage"
print("referral threshold", round(cfg.runtime.refer_below, 4), "-", cfg.runtime.refer_below_source,
      f"(test: {rows[0]['answered']} answered = {rows[0]['test_coverage']:.1%}, accuracy {rows[0]['accuracy']:.1%})")
info =export_package(system.eval(), cfg, sys.argv[2])
DiagnosisEngine.from_package(sys.argv[2])  # reload check
print("package", info["path"], round(info["file_bytes"] / 1e6, 2), "MB")
