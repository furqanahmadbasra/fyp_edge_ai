"""Check that the packed file reproduces the trained model. Requires PyTorch.

Three comparisons on the same images:
  A  original checkpoint (float32 training-time fake quantisation)            = reference
  B  packed file, ternary weights as integers, rest in 16-bit                 = what you would ship
  C  reference with its non-ternary parameters rounded to 16-bit              = isolates the 16-bit effect
B vs C isolates the packing of the ternary weights alone. Expect identical predictions and small logit
differences (about 1e-2): float rounding occasionally flips one 8-bit rounding step, and that propagates.
Predictions agreeing is the meaningful check; the logit difference only shows the scale of the noise.

  python -m deploy.verify --checkpoint best.pt --packed model_ternary.npz --manifest manifest.csv --n 64
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deploy.pack import load_packed  # noqa: E402
from step4_encoder.model import BitLinear  # noqa: E402
from train.ckpt import load_model  # noqa: E402
from train.dataset import ChestXrayDataset  # noqa: E402


def round_non_ternary_to_fp16(model):
    m = copy.deepcopy(model)
    bit = {n for n, mod in m.named_modules() if isinstance(mod, BitLinear)}
    with torch.no_grad():
        for pname, p in m.named_parameters():
            if pname.endswith(".weight") and pname.rsplit(".", 1)[0] in bit:
                continue  # ternary weights are re-derived from the float weights in the forward pass
            p.copy_(p.half().float())
    return m


@torch.no_grad()
def compare(ref_model, packed_model, x: torch.Tensor) -> dict:
    fp16_ref = round_non_ternary_to_fp16(ref_model).eval()
    la = ref_model(x)[1]
    lb = packed_model(x)[1]
    lc = fp16_ref(x)[1]
    return {
        "n": int(len(x)),
        "max_logit_diff_packed_vs_reference": float((lb - la).abs().max()),
        "max_logit_diff_packed_vs_fp16_reference": float((lb - lc).abs().max()),
        "argmax_agreement_packed_vs_reference": float((lb.argmax(1) == la.argmax(1)).float().mean()),
    }


def sample_images(manifest: pd.DataFrame, n: int, size: int, clahe: float, seed: int = 0) -> torch.Tensor:
    test = manifest[manifest["split"] == "test"]
    pick = test.sample(n=min(n, len(test)), random_state=seed)
    ds = ChestXrayDataset(pick.assign(split="test"), "test", image_size=size, clahe_clip=clahe)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--manifest", default=None, help="use real test images; otherwise random noise")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()

    ref, ck = load_model(args.checkpoint, "cpu")
    packed, _ = load_packed(args.packed)
    size = ck["encoder_kwargs"]["img_size"]
    if args.manifest:
        x = sample_images(pd.read_csv(args.manifest), args.n, size, 2.0)
    else:
        x = torch.randn(args.n, 1, size, size)
    r = compare(ref, packed, x)
    print(f"Images compared: {r['n']}")
    print(f"Prediction agreement, packed vs original: {100 * r['argmax_agreement_packed_vs_reference']:.2f}%")
    print(f"Max logit difference, packed vs original:           {r['max_logit_diff_packed_vs_reference']:.2e}")
    print(f"Max logit difference, packed vs fp16-rounded ref:   {r['max_logit_diff_packed_vs_fp16_reference']:.2e}"
          "   (ternary packing alone; small = rounding noise)")


if __name__ == "__main__":
    main()
