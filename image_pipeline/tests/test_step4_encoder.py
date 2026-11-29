"""Needs PyTorch. Skipped automatically when torch is not installed."""
import unittest

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from step4_encoder.model import BitLinear, ImageBranch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class Step4Encoder(unittest.TestCase):
    def test_bitlinear_weights_are_ternary(self):
        layer = BitLinear(16, 8)
        w_q = layer._quant_weight(layer.weight).detach()
        scale = layer.weight.abs().mean()
        levels = torch.unique((w_q / scale).round())
        self.assertTrue(set(levels.tolist()).issubset({-1.0, 0.0, 1.0}))

    def test_output_shapes(self):
        model = ImageBranch(num_classes=3, emb_dim=256, dim=64, depth=2, heads=2)
        z, logits = model(torch.randn(2, 1, 224, 224))
        self.assertEqual(tuple(z.shape), (2, 256))
        self.assertEqual(tuple(logits.shape), (2, 3))

    def test_backward_pass_reaches_quantised_weights(self):
        model = ImageBranch(num_classes=3, emb_dim=256, dim=64, depth=2, heads=2)
        _, logits = model(torch.randn(2, 1, 224, 224))
        logits.sum().backward()
        self.assertIsNotNone(model.encoder.blocks[0].qkv.weight.grad)


if __name__ == "__main__":
    unittest.main()
