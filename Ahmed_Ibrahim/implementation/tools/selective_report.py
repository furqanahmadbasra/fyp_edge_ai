"""Risk-coverage report for a trained text student (run it where PyTorch works, for example Colab).

    python tools/selective_report.py --checkpoint /content/sweep/best_student_text.pt \\
        --run-dir /content/sweep/s_v2_sum_w0.5 --cohort /content/nhamcs_cohort.csv

--run-dir is the run the checkpoint came from; it supplies the patient-level split (splits/text.json), so the
validation and test visits are the same ones used in training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ternary_diagnostic.config import config_from_dict  # noqa: E402
from ternary_diagnostic.evaluation.selective import format_selective, selective_report  # noqa: E402
from ternary_diagnostic.models.unimodal import build_unimodal  # noqa: E402
from ternary_diagnostic.pipelines.context import RunContext  # noqa: E402
from ternary_diagnostic.pipelines.data import build_datasets, make_loader  # noqa: E402
from ternary_diagnostic.quantization import set_quantization  # noqa: E402
from ternary_diagnostic.utils import get_logger, load_checkpoint, resolve_device  # noqa: E402


@torch.no_grad()
def probabilities(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    probs, labels = [], []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        probs.append(model(inputs)["logits"].float().softmax(-1).cpu())
        labels.append(batch["label"])
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--out", default=None, help="where to write the JSON report (default: <run-dir>/reports)")
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.checkpoint)
    cfg = config_from_dict(checkpoint["config"])
    cfg.paths.cohort_csv, cfg.paths.output_dir = args.cohort, args.run_dir
    device = resolve_device(cfg.train.device)
    ctx = RunContext(cfg, Path(args.run_dir), device, get_logger())

    model = build_unimodal("text", cfg)
    model.load_state_dict(checkpoint["model"])
    set_quantization(model, cfg.quant.enabled)  # evaluate the ternary model, as in training
    model.to(device).eval()

    datasets = build_datasets("text", ctx)
    val_p, val_y = probabilities(model, make_loader(datasets["val"], "text", cfg.train, train=False), device)
    test_p, test_y = probabilities(model, make_loader(datasets["test"], "text", cfg.train, train=False), device)
    rows = selective_report(val_p, val_y, test_p, test_y)
    print(format_selective(rows))
    out = Path(args.out) if args.out else Path(args.run_dir) / "reports" / "selective_text.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": args.checkpoint, "rows": rows}, indent=2), encoding="utf-8")
    print("written:", out)


if __name__ == "__main__":
    main()
