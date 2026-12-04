"""Needs PyTorch. Runs steps 1 to 6 end to end on a synthetic image."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from step4_encoder.model import ImageBranch
    from pipeline import ImagePipeline
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

THRESHOLDS = {"ood": None, "class": [0.9, 0.7, 0.7]}


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PipelineEndToEnd(unittest.TestCase):
    def _make_checkpoint(self, tmp: Path) -> Path:
        kwargs = dict(img_size=224, patch=16, in_chans=1, dim=32, depth=1, heads=2, mlp_ratio=2)
        model = ImageBranch(num_classes=3, emb_dim=256, **kwargs)
        path = tmp / "ckpt.pt"
        torch.save({"state_dict": model.state_dict(), "encoder_kwargs": kwargs,
                    "num_classes": 3, "emb_dim": 256}, path)
        return path

    def test_good_image_goes_through_all_steps(self):
        tmp = Path(tempfile.mkdtemp())
        img = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
        img_path = tmp / "xray.png"
        cv2.imwrite(str(img_path), img)
        pipe = ImagePipeline(str(self._make_checkpoint(tmp)), THRESHOLDS)
        result = pipe.run(str(img_path))
        self.assertEqual(len(result["z_img"]), 256)
        self.assertEqual(len(result["probs"]), 3)
        self.assertIn(result["decision"], {0, 1, 2, 3})
        self.assertTrue(result["quality"]["usable"])

    def test_blank_image_is_never_called_healthy(self):
        tmp = Path(tempfile.mkdtemp())
        img_path = tmp / "blank.png"
        cv2.imwrite(str(img_path), np.full((300, 300), 128, dtype=np.uint8))
        pipe = ImagePipeline(str(self._make_checkpoint(tmp)), THRESHOLDS)
        result = pipe.run(str(img_path))
        self.assertEqual(result["decision_name"], "Others")
        self.assertEqual(result["reason"], "poor_quality")


if __name__ == "__main__":
    unittest.main()
