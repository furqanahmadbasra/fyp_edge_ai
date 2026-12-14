"""Interface-test package: the trained text student plus the untrained reference audio and radiograph encoders.

    python tools/build_demo_package.py <text student .pt> <out .pt>

Equal reliability (averaging), as in tools/build_mvs_package.py. Only for the interface test (TC-S01) and the
screenshots; audio and radiograph outputs of this package carry no clinical meaning.
"""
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
info = export_package(system.eval(), cfg, sys.argv[2])
DiagnosisEngine.from_package(sys.argv[2])  # reload check
print("package", info["path"], round(info["file_bytes"] / 1e6, 2), "MB")
