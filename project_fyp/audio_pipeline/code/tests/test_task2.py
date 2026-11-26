import unittest

import torch
import torch.nn as nn

from audio.cnn_blocks import ResidualConvBlock, DualScaleFrontend
from audio.sincnet import SincConv1d
from audio.pooling import TemporalAttentionPooling, MaskedMeanTopKPooling
from audio.audio_encoder import MaskedGlobalChunkNorm


class TestAudioFrontend(unittest.TestCase):
    def test_front_end_shapes_and_finite_outputs(self):
        waveform = torch.randn(2, 1, 8000)
        sinc = SincConv1d(
            out_channels=80, kernel_size=251, stride=10, sample_rate=16000
        )
        blocks = nn.Sequential(
            ResidualConvBlock(80, 96),
            ResidualConvBlock(96, 128),
            ResidualConvBlock(128, 192),
        )

        sinc_output = sinc(waveform)
        cnn_output = blocks(sinc_output)

        self.assertEqual(tuple(sinc_output.shape), (2, 80, 775))
        self.assertEqual(tuple(cnn_output.shape), (2, 192, 97))
        self.assertTrue(torch.isfinite(cnn_output).all())

    def test_dual_scale_frontend_shapes_and_gradients(self):
        frontend = DualScaleFrontend(in_channels=80, fast_channels=(48, 64, 96), slow_channels=(48, 64, 96), fused_channels=192)
        sinc_output = torch.randn(2, 80, 775)
        fused, f3, s3 = frontend(sinc_output)

        self.assertEqual(tuple(f3.shape), (2, 96, 97))
        self.assertEqual(tuple(s3.shape), (2, 96, 97))
        self.assertEqual(tuple(fused.shape), (2, 192, 97))
        self.assertTrue(torch.isfinite(fused).all())

        loss = fused.sum()
        loss.backward()
        self.assertIsNotNone(frontend.fast_cnn1.conv.weight.grad)
        self.assertIsNotNone(frontend.slow_cnn1.conv.weight.grad)
        self.assertIsNotNone(frontend.fusion_conv.weight.grad)

    def test_temporal_attention_pooling_masking(self):
        attn_pool = TemporalAttentionPooling(d_model=256, attn_hidden=64)
        x = torch.randn(2, 100, 256)
        mask = torch.ones(2, 100)
        mask[1, 60:] = 0.0  # mask last 40 tokens in sample 1

        pooled, weights = attn_pool(x, mask)
        self.assertEqual(tuple(pooled.shape), (2, 256))
        self.assertEqual(tuple(weights.shape), (2, 100))

        # Check that weights sum to ~1.0
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5))

        # Check that masked tokens have zero weight
        self.assertTrue(torch.allclose(weights[1, 60:], torch.zeros(40), atol=1e-6))

        # Verify gradient flow
        loss = pooled.sum()
        loss.backward()
        self.assertIsNotNone(attn_pool.proj[0].weight.grad)
        self.assertTrue(torch.isfinite(attn_pool.proj[0].weight.grad).all())

    def test_front_end_parameters_receive_gradients(self):
        torch.manual_seed(42)
        sinc = SincConv1d(
            out_channels=16, kernel_size=31, stride=4, sample_rate=16000
        )
        block = ResidualConvBlock(16, 16)
        classifier = nn.Linear(16, 4)

        waveform = torch.randn(2, 1, 1024)
        labels = torch.tensor([0, 2])
        features = block(sinc(waveform)).transpose(1, 2)
        logits = classifier(features.mean(dim=1))
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()

        self.assertIsNotNone(sinc.low_raw.grad)
        self.assertTrue(torch.isfinite(sinc.low_raw.grad).all())
        self.assertIsNotNone(block.conv.weight.grad)
        self.assertTrue(torch.isfinite(block.conv.weight.grad).all())

    def test_sinc_range_chunk_norm_and_mean_topk_pooling(self):
        sinc = SincConv1d(out_channels=80, kernel_size=251, stride=10, sample_rate=16000)
        low, high = sinc.cutoff_frequencies()
        self.assertGreaterEqual(float(low.min().item()), 80.0 - 1e-4)
        self.assertLessEqual(float(high.max().item()), 2200.0 + 1e-4)

        chunk_norm = MaskedGlobalChunkNorm(80)
        x = torch.rand(2, 80, 100) + 0.01
        x[:, :, :20] *= 50.0  # simulate loud transient burst
        mask = torch.ones(2, 100)
        mask[:, 80:] = 0.0
        y = chunk_norm(x, mask)
        self.assertEqual(torch.count_nonzero(y[:, :, 80:]), 0)
        self.assertGreater(float(y[0, :, 0].std().item() / y[0, :, 50].std().item()), 10.0)

        pool = MaskedMeanTopKPooling(top_k=16, mean_weight=0.7, topk_weight=0.3)
        seq = torch.randn(2, 100, 64, requires_grad=True)
        pooled, sal = pool(seq, mask)
        self.assertEqual(tuple(pooled.shape), (2, 64))
        self.assertTrue(torch.allclose(sal[:, 80:], torch.zeros(2, 20)))
        pooled.sum().backward()
        self.assertTrue(torch.isfinite(seq.grad).all())
