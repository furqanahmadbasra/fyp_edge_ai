"""Needs PyTorch: FP32 switch, gradual ternary strength, distillation loss, best-checkpoint rule."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from step4_encoder.model import ImageBranch
    from train.ckpt import load_model
    from train.distill import distillation_loss
    from train.train import quant_strength_for, train
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

KW = dict(img_size=64, dim=32, depth=1, heads=2, mlp_ratio=2)


def tiny_cfg():
    return {"others_mode": "trained", "image": {"size": 64, "in_chans": 1, "clahe_clip": 2.0},
            "encoder": {"patch": 16, "dim": 32, "depth": 1, "heads": 2, "mlp_ratio": 2,
                        "emb_dim": 256, "act_bits": 8}}


def tiny_manifest(tmp):
    rows = []
    for i in range(80):
        p = tmp / f"img{i}.png"
        cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 80), dtype=np.uint8))
        rows.append({"path": str(p), "dataset": "tiny", "label": i % 4, "split": "val" if i % 5 == 0 else "train",
                     "source_label": "No Finding"})
    return pd.DataFrame(rows)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class SwitchTests(unittest.TestCase):
    def test_fp32_model_has_no_quantisation(self):
        m = ImageBranch(4, 256, quantize=False, **KW)
        x = torch.randn(1, 1, 64, 64)
        ref = ImageBranch(4, 256, quantize=True, **KW)
        ref.load_state_dict(m.state_dict())
        ref.set_quant_strength(0.0)
        self.assertTrue(torch.allclose(m(x)[1], ref(x)[1], atol=1e-6))
        m.set_quant_strength(1.0)  # must be ignored by an FP32 model
        self.assertTrue(all(not l.quantize and l.strength == 0.0 for l in m.bit_linears()))

    def test_strength_schedule(self):
        self.assertEqual([quant_strength_for(e, 0) for e in (1, 2)], [1.0, 1.0])
        self.assertEqual([quant_strength_for(e, 3) for e in (1, 2, 3, 4, 5)], [0.25, 0.5, 0.75, 1.0, 1.0])

    def test_kd_loss_zero_extra_when_student_equals_teacher(self):
        logits = torch.randn(6, 4)
        y = torch.randint(0, 4, (6,))
        loss, parts = distillation_loss(logits, logits.clone(), y, alpha=0.5, temperature=2.0)
        self.assertAlmostEqual(parts["kd"], 0.0, places=5)
        self.assertGreater(parts["ce"], 0.0)

    def test_kd_gradient_flows_to_student_only(self):
        s = torch.randn(6, 4, requires_grad=True)
        t = torch.randn(6, 4, requires_grad=True)
        loss, _ = distillation_loss(s, t, torch.randint(0, 4, (6,)))
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertIsNone(t.grad)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class WorkflowSmoke(unittest.TestCase):
    def test_teacher_then_student(self):
        tmp = Path(tempfile.mkdtemp())
        man = tiny_manifest(tmp)
        dev = torch.device("cpu")
        train(man, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "t"), device=dev,
              per_class=8, quantize=False)
        t_model, t_ck = load_model(str(tmp / "t" / "best.pt"))
        self.assertFalse(t_ck["encoder_kwargs"]["quantize"])
        self.assertEqual(t_ck["mode"], "fp32")

        # student: 3 epochs, warmup 1 -> epoch 1 is gradual (strength 0.5), epochs 2-3 fully ternary
        train(man, tiny_cfg(), epochs=3, batch=8, lr=1e-3, out_dir=str(tmp / "s"), device=dev, per_class=8,
              quantize=True, init_from=str(tmp / "t" / "best.pt"), teacher=str(tmp / "t" / "best.pt"),
              ternary_warmup=1)
        s_ck = torch.load(tmp / "s" / "best.pt")
        self.assertEqual(s_ck["mode"], "ternary")
        self.assertGreaterEqual(s_ck["epoch"], 2)  # a gradual-switch epoch is never saved as best

    def test_student_rejects_ternary_teacher(self):
        tmp = Path(tempfile.mkdtemp())
        man = tiny_manifest(tmp)
        dev = torch.device("cpu")
        train(man, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "a"), device=dev, per_class=8)
        with self.assertRaises(ValueError):
            train(man, tiny_cfg(), epochs=1, batch=8, lr=1e-3, out_dir=str(tmp / "b"), device=dev,
                  per_class=8, teacher=str(tmp / "a" / "best.pt"))


if __name__ == "__main__":
    unittest.main()
