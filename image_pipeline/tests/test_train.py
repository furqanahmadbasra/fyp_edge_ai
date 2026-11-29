"""Needs PyTorch. Runs a one-epoch smoke test on tiny synthetic images."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tests._setup import ROOT  # noqa: F401

try:
    import torch  # noqa: F401
    from train.train import train
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def tiny_cfg():
    return {
        "others_mode": "dump",
        "image": {"size": 64, "in_chans": 1, "clahe_clip": 2.0},
        "encoder": {"patch": 16, "dim": 32, "depth": 1, "heads": 2, "mlp_ratio": 2,
                    "emb_dim": 256, "act_bits": 8},
    }


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TrainSmoke(unittest.TestCase):
    def test_one_epoch_writes_checkpoint(self):
        tmp = Path(tempfile.mkdtemp())
        rows = []
        for i in range(30):
            p = tmp / f"img{i}.png"
            cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 80), dtype=np.uint8))
            split = ["train", "train", "val"][i % 3]
            rows.append({"path": str(p), "label": i % 3, "split": split})
        manifest = pd.DataFrame(rows)
        out = tmp / "best.pt"
        f1 = train(manifest, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_path=str(out))
        self.assertTrue(out.exists())
        self.assertGreaterEqual(f1, 0.0)


if __name__ == "__main__":
    unittest.main()
