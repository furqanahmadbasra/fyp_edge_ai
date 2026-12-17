"""Load a trained image-branch checkpoint. Requires PyTorch."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step4_encoder.model import ImageBranch  # noqa: E402


def load_model(path: str, device="cpu") -> tuple[ImageBranch, dict]:
    """Rebuild the network from the settings stored in the checkpoint and load its weights.

    Old checkpoints have no 'quantize' key; they were all ternary, so it defaults to True.
    Returns the model in eval mode and the raw checkpoint dict.
    """
    ckpt = torch.load(path, map_location=device)
    kwargs = dict(ckpt["encoder_kwargs"])
    kwargs.setdefault("quantize", True)
    model = ImageBranch(num_classes=ckpt["num_classes"], emb_dim=ckpt["emb_dim"], **kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
