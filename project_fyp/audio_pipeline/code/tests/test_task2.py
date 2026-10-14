import unittest

import torch
import torch.nn as nn

from audio.cnn_blocks import ResidualConvBlock
from audio.sincnet import SincConv1d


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
