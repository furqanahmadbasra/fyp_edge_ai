"""Needs PyTorch. Runs evaluation on a tiny trained checkpoint."""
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
    from train.evaluate import run_split, summarise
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
class EvaluateSmoke(unittest.TestCase):
    def test_test_split_predictions(self):
        tmp = Path(tempfile.mkdtemp())
        rows = []
        for i in range(36):
            p = tmp / f"img{i}.png"
            cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 80), dtype=np.uint8))
            split = ["train", "val", "test"][i % 3]
            label = i % 4  # includes Others (3), so referral is measured
            rows.append({"path": str(p), "dataset": "tiny", "group_id": str(i),
                         "source_label": "x", "label": label, "split": split})
        manifest = pd.DataFrame(rows)
        ckpt = tmp / "best.pt"
        train(manifest, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "c"),
              device=torch.device("cpu"))

        thr = {"ood": None, "class": [0.9, 0.7, 0.7]}
        preds = run_split(manifest, str(tmp / "c" / "best.pt"), "test", thr,
                          torch.device("cpu"), batch=4, workers=0, image_size=64)
        n_test = int((manifest["split"] == "test").sum())
        self.assertEqual(len(preds), n_test)
        self.assertTrue(set(preds["decision"]).issubset({0, 1, 2, 3}))
        summary = summarise(preds)
        self.assertEqual(summary["n_images"], n_test)
        self.assertIn("tiny", summary["per_dataset"])


if __name__ == "__main__":
    unittest.main()
