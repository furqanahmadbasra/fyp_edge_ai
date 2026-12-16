"""Pack a trained ternary checkpoint into a small file, and load it back. Requires PyTorch + NumPy.

What is stored
  ternary weights   every BitLinear weight as 2 bits (codes 0,1,2 for -1,0,+1), 4 weights per byte,
                    plus ONE float32 scale per layer
  everything else   biases, LayerNorms, patch embedding, position/CLS tokens, projector, classifier
                    as 16-bit floats
Also reported: the size if the ternary weights were packed at the ideal 1.58 bits (5 values per byte).

  python -m deploy.pack --checkpoint checkpoints/best.pt --out model_ternary.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step4_encoder.model import BitLinear, ImageBranch  # noqa: E402
from train.ckpt import load_model  # noqa: E402


def ternarize(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Same rule as BitLinear: divide by the mean absolute value, round, clip to -1..1."""
    scale = max(float(np.abs(w).mean()), 1e-5)
    q = np.clip(np.rint(w / scale), -1, 1).astype(np.int8)
    return q, np.float32(scale)


def pack_ternary(q: np.ndarray) -> np.ndarray:
    """int8 array of -1/0/+1 -> uint8 array, 4 values per byte (2 bits each)."""
    codes = (q.reshape(-1) + 1).astype(np.uint8)          # 0,1,2
    pad = (-len(codes)) % 4
    if pad:
        codes = np.concatenate([codes, np.ones(pad, dtype=np.uint8)])  # pad with code 1 (= 0)
    c = codes.reshape(-1, 4)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8)


def unpack_ternary(packed: np.ndarray, shape: tuple) -> np.ndarray:
    n = int(np.prod(shape))
    c = np.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], axis=1).reshape(-1)[:n]
    return (c.astype(np.int8) - 1).reshape(shape)


def pack_checkpoint(checkpoint: str, out_path: str) -> dict:
    model, ckpt = load_model(checkpoint, "cpu")
    kwargs = dict(ckpt["encoder_kwargs"])
    if not kwargs.get("quantize", True):
        raise ValueError("This is an FP32 checkpoint. Pack the ternary student, not the teacher.")
    arrays, n_tern, fp_params = {}, 0, 0
    bit_names = {n for n, m in model.named_modules() if isinstance(m, BitLinear)}
    for name in sorted(bit_names):
        layer = model.get_submodule(name)
        q, scale = ternarize(layer.weight.detach().numpy())
        arrays[f"tern.{name}.w2"] = pack_ternary(q)
        arrays[f"tern.{name}.shape"] = np.array(q.shape, dtype=np.int64)
        arrays[f"tern.{name}.scale"] = np.array([scale], dtype=np.float32)
        arrays[f"fp.{name}.bias"] = layer.bias.detach().numpy().astype(np.float16)
        n_tern += q.size
        fp_params += layer.bias.numel()
    for pname, p in model.named_parameters():
        owner = pname.rsplit(".", 1)[0]
        if owner in bit_names:
            continue
        arrays[f"fp.{pname}"] = p.detach().numpy().astype(np.float16)
        fp_params += p.numel()
    meta = {"encoder_kwargs": kwargs, "num_classes": ckpt["num_classes"], "emb_dim": ckpt["emb_dim"],
            "bit_layers": sorted(bit_names)}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(out_path, **arrays)  # uncompressed on purpose: the size is the honest packed size
    size = Path(out_path).stat().st_size
    ideal = math.ceil(n_tern / 5) + 2 * fp_params + 4 * len(bit_names)
    info = {"ternary_params": n_tern, "other_params": fp_params,
            "file_bytes": size, "file_mb": size / 1e6,
            "ideal_158bit_mb": ideal / 1e6,
            "fp32_equivalent_mb": 4 * (n_tern + fp_params) / 1e6}
    info["ratio_vs_fp32"] = info["fp32_equivalent_mb"] / info["file_mb"]
    return info


class PackedBitLinear(nn.Module):
    """Inference-only layer that works on the unpacked INTEGER ternary weights.

    y = (int8 activations x ternary weights, summed as integers) * (activation scale * weight scale) + bias
    The integer sum is done as a float64 matrix product of integer-valued numbers, which is exact here
    (largest possible sum is 127 x 768, far below 2^53), so it equals a true integer accumulate.
    """

    def __init__(self, w_int8: np.ndarray, scale: float, bias: np.ndarray, act_bits: int = 8):
        super().__init__()
        self.register_buffer("w_int", torch.from_numpy(w_int8.astype(np.float64)))
        self.scale = float(scale)
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)))
        self.qmax = 2 ** (act_bits - 1) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_x = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / self.qmax
        x_int = (x / s_x).round().clamp(-self.qmax, self.qmax)
        y_int = x_int.double() @ self.w_int.t()
        return (y_int * (s_x.double() * self.scale)).float() + self.bias


def load_packed(path: str) -> tuple[ImageBranch, dict]:
    """Rebuild the model from the packed file alone (no checkpoint needed)."""
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    kwargs = dict(meta["encoder_kwargs"])
    model = ImageBranch(num_classes=meta["num_classes"], emb_dim=meta["emb_dim"], **kwargs)
    for name in meta["bit_layers"]:
        shape = tuple(int(v) for v in z[f"tern.{name}.shape"])
        w = unpack_ternary(z[f"tern.{name}.w2"], shape)
        layer = PackedBitLinear(w, float(z[f"tern.{name}.scale"][0]), z[f"fp.{name}.bias"].astype(np.float32),
                                kwargs.get("act_bits", 8))
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, child, layer)
    bit_names = set(meta["bit_layers"])
    with torch.no_grad():
        for pname, p in model.named_parameters():
            p.copy_(torch.from_numpy(z[f"fp.{pname}"].astype(np.float32)))
    model.eval()
    return model, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="model_ternary.npz")
    args = ap.parse_args()
    info = pack_checkpoint(args.checkpoint, args.out)
    print(f"Ternary weights:        {info['ternary_params']:,}")
    print(f"Other parameters (16-bit): {info['other_params']:,}")
    print(f"Packed file ({args.out}): {info['file_mb']:.3f} MB   <- 2 bits per ternary weight")
    print(f"Ideal 1.58-bit packing:    {info['ideal_158bit_mb']:.3f} MB (estimate, not written)")
    print(f"FP32 equivalent:           {info['fp32_equivalent_mb']:.3f} MB")
    print(f"Reduction vs FP32:         {info['ratio_vs_fp32']:.1f}x")


if __name__ == "__main__":
    main()
