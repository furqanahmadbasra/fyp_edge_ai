"""Needs PyTorch. Trains one epoch, then resumes to two epochs, on tiny synthetic images."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from train.train import train
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def tiny_cfg():
    return {
        "others_mode": "trained",
        "image": {"size": 64, "in_chans": 1, "clahe_clip": 2.0},
        "encoder": {"patch": 16, "dim": 32, "depth": 1, "heads": 2, "mlp_ratio": 2,
                    "emb_dim": 256, "act_bits": 8},
    }


def tiny_manifest(tmp: Path) -> pd.DataFrame:
    rows = []
    for i in range(80):
        p = tmp / f"img{i}.png"
        cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 80), dtype=np.uint8))
        rows.append({"path": str(p), "label": i % 4, "split": "val" if i % 5 == 0 else "train"})
    return pd.DataFrame(rows)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TrainSmoke(unittest.TestCase):
    def test_train_then_resume(self):
        tmp = Path(tempfile.mkdtemp())
        manifest = tiny_manifest(tmp)
        out_dir = tmp / "ckpt"
        device = torch.device("cpu")

        train(manifest, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_dir=str(out_dir),
              device=device, per_class=8)
        self.assertTrue((out_dir / "best.pt").exists())
        self.assertEqual(torch.load(out_dir / "last.pt")["num_classes"], 4)
        self.assertEqual(torch.load(out_dir / "last.pt")["epoch"], 1)

        train(manifest, tiny_cfg(), epochs=2, batch=8, lr=1e-3, out_dir=str(out_dir),
              device=device, per_class=8)
        self.assertEqual(torch.load(out_dir / "last.pt")["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
