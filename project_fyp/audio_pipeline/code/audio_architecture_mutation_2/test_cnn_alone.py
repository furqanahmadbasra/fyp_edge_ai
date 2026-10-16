import os
import sys
import unittest
import torch
import torch.nn as nn
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio_architecture_mutation_2.cnn_blocks import ConvStem1d, ResidualConvBlock
from audio_architecture_mutation_2.cnn_alone_classifier import AudioCNNAloneClassifier
from audio_architecture_mutation_2.metrics import aggregate_predictions


class TestCNNAloneArchitecture(unittest.TestCase):
    def test_stem_and_residual_block_shapes(self):
        batch_size = 2
        input_samples = 80000
        stem = ConvStem1d(in_channels=1, out_channels=64, kernel_size=11, stride=5)
        res_block = ResidualConvBlock(in_channels=64, out_channels=96, kernel_size=5, stride=2)

        x = torch.randn(batch_size, 1, input_samples)
        stem_out = stem(x)
        expected_stem_len = input_samples // 5
        self.assertEqual(tuple(stem_out.shape), (batch_size, 64, expected_stem_len))

        block_out = res_block(stem_out)
        expected_block_len = expected_stem_len // 2
        self.assertEqual(tuple(block_out.shape), (batch_size, 96, expected_block_len))
        self.assertTrue(torch.isfinite(block_out).all())

    def test_cnn_alone_classifier_cpu_forward_backward(self):
        batch_size = 2
        input_samples = 8000
        num_classes = 4

        model = AudioCNNAloneClassifier(
            num_classes=num_classes,
            embedding_dim=128,
            input_samples=input_samples,
            sample_rate=16000,
            stem_channels=32,
            stem_kernel_size=11,
            stem_stride=5,
            stage_channels=(48, 64, 96, 128),
            stage_strides=(2, 2, 2, 2),
            num_refinement_blocks=1,
            kernel_size=5,
            dropout=0.3,
        )

        waveform = torch.randn(batch_size, 1, input_samples)
        valid_samples = torch.tensor([8000, 6000])
        labels = torch.tensor([0, 3])

        logits, embedding, shapes = model(waveform, valid_samples, return_shapes=True)

        self.assertEqual(tuple(logits.shape), (batch_size, num_classes))
        self.assertEqual(tuple(embedding.shape), (batch_size, 128))
        self.assertTrue(torch.isfinite(logits).all())

        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.encoder.stem.conv.weight.grad)
        self.assertTrue(torch.isfinite(model.encoder.stem.conv.weight.grad).all())
        self.assertIsNotNone(model.classifier.weight.grad)
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())

    def test_patient_aggregation(self):
        chunk_results = [
            {
                "patient_id": "p1",
                "source_recording_id": "rec_a",
                "channel_id": "ch0",
                "logits": np.array([4.0, 1.0, 0.0, 0.0]),
                "label": 0,
            },
            {
                "patient_id": "p1",
                "source_recording_id": "rec_b",
                "channel_id": "ch0",
                "logits": np.array([0.0, 5.0, 0.0, 0.0]),
                "label": 0,
            },
        ]
        y_true, y_pred, y_probs, patient_logits = aggregate_predictions(chunk_results)
        self.assertEqual(y_true.tolist(), [0])
        self.assertEqual(y_pred.tolist(), [1])
        self.assertEqual(patient_logits.shape, (1, 4))
        self.assertTrue(np.allclose(patient_logits[0], [2.0, 3.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
