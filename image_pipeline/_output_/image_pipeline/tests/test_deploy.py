"""Needs PyTorch: packing is lossless for the ternary weights, and the packed model matches."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._setup import ROOT  # noqa: F401

try:
    import torch
    from step4_encoder.model import ImageBranch
    from deploy.pack import load_packed, pack_checkpoint, pack_ternary, ternarize, unpack_ternary
    from deploy.verify import compare
    from train.ckpt import load_model
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PackTests(unittest.TestCase):
    def test_pack_unpack_roundtrip_all_lengths(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 3, 4, 5, 7, 8, 13, 100):
            q = rng.integers(-1, 2, size=(n,)).astype(np.int8)
            back = unpack_ternary(pack_ternary(q), (n,))
            self.assertTrue(np.array_equal(q, back))
        q2 = rng.integers(-1, 2, size=(6, 10)).astype(np.int8)
        self.assertTrue(np.array_equal(unpack_ternary(pack_ternary(q2), (6, 10)), q2))

    def test_ternarize_matches_bitlinear(self):
        from step4_encoder.model import BitLinear
        layer = BitLinear(16, 8)
        q, scale = ternarize(layer.weight.detach().numpy())
        ref = (layer._quant_weight(layer.weight).detach() / layer.weight.abs().mean().detach()).round().numpy()
        self.assertTrue(np.array_equal(q, ref.astype(np.int8)))

    def test_packed_model_matches_original(self):
        tmp = Path(tempfile.mkdtemp())
        kw = dict(img_size=64, patch=16, in_chans=1, dim=32, depth=2, heads=2, mlp_ratio=2, act_bits=8, quantize=True)
        torch.manual_seed(0)
        m = ImageBranch(4, 256, **kw)
        torch.save({"state_dict": m.state_dict(), "encoder_kwargs": kw, "num_classes": 4, "emb_dim": 256},
                   tmp / "c.pt")
        info = pack_checkpoint(str(tmp / "c.pt"), str(tmp / "m.npz"))
        self.assertLess(info["file_mb"], info["fp32_equivalent_mb"])  # tiny test model: most params are non-ternary
        ref, _ = load_model(str(tmp / "c.pt"))
        packed, _ = load_packed(str(tmp / "m.npz"))
        r = compare(ref, packed, torch.randn(6, 1, 64, 64))
        self.assertLess(r["max_logit_diff_packed_vs_fp16_reference"], 1e-3)
        self.assertGreaterEqual(r["argmax_agreement_packed_vs_reference"], 5 / 6)

    def test_fp32_checkpoint_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        kw = dict(img_size=64, patch=16, in_chans=1, dim=32, depth=1, heads=2, mlp_ratio=2, act_bits=8, quantize=False)
        m = ImageBranch(4, 256, **kw)
        torch.save({"state_dict": m.state_dict(), "encoder_kwargs": kw, "num_classes": 4, "emb_dim": 256}, tmp / "t.pt")
        with self.assertRaises(ValueError):
            pack_checkpoint(str(tmp / "t.pt"), str(tmp / "x.npz"))


if __name__ == "__main__":
    unittest.main()
