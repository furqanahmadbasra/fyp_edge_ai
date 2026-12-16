"""Assemble the minimum viable solution (MVS) from three separately trained ternary branches.

    python tools/build_mvs_package.py --audio <audio student .pt> --image <image student .pt> --text <text student .pt> \
        --out mvs_package.pt

The proposal defines the MVS as "three quantized encoders, each giving its own diagnosis, combined by averaging and
running offline in a local interface". Each branch is trained in its own Colab run, so this tool joins the three student
checkpoints into one model package: every available branch gets the same fusion weight and the final logits are the mean
of the branch logits (beta = 0, reliability scores equal). The learned fusion of the full system replaces this in
Semester 8. Each checkpoint carries its own configuration, so the branch architectures (vocabulary, biases, precision of
the state-space projections) are taken from the run that trained them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ternary_diagnostic.config import ExperimentConfig, config_from_dict  # noqa: E402
from ternary_diagnostic.constants import MODALITIES  # noqa: E402
from ternary_diagnostic.export import DiagnosisEngine, export_package  # noqa: E402
from ternary_diagnostic.models import TernaryDiagnostic  # noqa: E402
from ternary_diagnostic.utils import load_checkpoint  # noqa: E402

SECTION = {"audio": "audio", "image": "image", "text": "text"}


def assemble(checkpoints: dict[str, str | Path], max_windows: int = 2) -> tuple[TernaryDiagnostic, ExperimentConfig]:
    missing = [m for m in MODALITIES if m not in checkpoints]
    if missing:
        raise ValueError(f"the MVS needs a trained checkpoint for every branch; missing: {missing}")
    loaded = {m: load_checkpoint(path) for m, path in checkpoints.items()}
    cfg = ExperimentConfig()
    bits, heads = set(), set()
    for modality, ckpt in loaded.items():
        branch_cfg = config_from_dict(ckpt["config"])
        setattr(cfg, SECTION[modality], getattr(branch_cfg, SECTION[modality]))
        bits.add(branch_cfg.quant.activation_bits)
        heads.add((branch_cfg.fusion.head_hidden, branch_cfg.fusion.head_dropout))
        cfg.quant = branch_cfg.quant
        cfg.fusion = branch_cfg.fusion  # the branch classifier heads are sized by the fusion settings
    if len(bits) != 1:
        raise ValueError(f"the branches were trained with different activation precisions: {sorted(bits)}")
    if len(heads) != 1:
        raise ValueError(f"the branches were trained with different classifier-head sizes: {sorted(heads)}")
    if len({cfg.audio.embed_dim, cfg.image.embed_dim, cfg.text.embed_dim, cfg.fusion.dim}) != 1:
        raise ValueError("all branch embeddings must have the size of the fusion space")
    cfg.audio.max_windows = max_windows
    cfg.audio.adversarial_source_weight = 0.0  # training-only head; not part of the package
    system = TernaryDiagnostic(cfg)
    for modality, ckpt in loaded.items():
        state = {k: v for k, v in ckpt["model"].items() if not k.startswith("source_head.")}
        system.branches[modality].load_state_dict(state)
    with torch.no_grad():  # equal reliability for every available branch -> plain averaging of branch logits
        for head in system.reliability.values():
            head.net[-1].weight.zero_()
            head.net[-1].bias.zero_()
        system.fusion.set_beta(0.0)
    return system.eval(), cfg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for modality in MODALITIES:
        parser.add_argument(f"--{modality}", required=True, help=f"trained {modality} student checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--windows", type=int, default=2, help="audio windows analysed per recording")
    args = parser.parse_args(argv)
    system, cfg = assemble({m: getattr(args, m) for m in MODALITIES}, args.windows)
    info = export_package(system, cfg, args.out)
    DiagnosisEngine.from_package(args.out)  # reload check: the package must load into the integer path
    print(f"MVS package written to {info['path']} ({info['file_bytes'] / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
