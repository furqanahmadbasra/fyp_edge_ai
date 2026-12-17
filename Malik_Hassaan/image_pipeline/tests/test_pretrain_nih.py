"""Needs PyTorch: 14-finding pre-training runs and saves an encoder the FP32 teacher can load."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from train.dataset import NIH_FINDINGS, findings_vector
    from train.pretrain_nih import pretrain
    from train.train import train
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class FindingsVectorTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_vector(self):
        v = findings_vector("Effusion|Mass")
        self.assertEqual(v.sum(), 2)
        self.assertEqual(v[NIH_FINDINGS.index("Mass")], 1)
        self.assertEqual(findings_vector("No Finding").sum(), 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PretrainSmoke(unittest.TestCase):
    def test_pretrain_then_teacher_init(self):
        tmp = Path(tempfile.mkdtemp())
        labels = ["No Finding", "Effusion", "Emphysema|Nodule", "Pneumonia"]
        rows = []
        for i in range(60):
            p = tmp / f"i{i}.png"
            cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 80), dtype=np.uint8))
            rows.append({"path": str(p), "dataset": "chestxray14", "group_id": str(i),
                         "source_label": labels[i % 4], "label": i % 4,
                         "split": "val" if i % 5 == 0 else "train"})
        man = pd.DataFrame(rows)
        cfg = {"image": {"size": 64, "in_chans": 1, "clahe_clip": 2.0},
               "encoder": {"patch": 16, "dim": 32, "depth": 1, "heads": 2, "mlp_ratio": 2,
                           "emb_dim": 256, "act_bits": 8}}
        pretrain(man, cfg, epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "p"), device=torch.device("cpu"),
                 per_epoch=16, val_n=12)
        self.assertTrue((tmp / "p" / "encoder.pt").exists())
        train(man, cfg, epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "t"), device=torch.device("cpu"),
              per_class=8, quantize=False, init_encoder=str(tmp / "p" / "encoder.pt"))
        self.assertTrue((tmp / "t" / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
