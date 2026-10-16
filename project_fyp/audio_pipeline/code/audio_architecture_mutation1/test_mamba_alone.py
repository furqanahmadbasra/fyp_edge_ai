import os
import sys
import unittest
import torch
import torch.nn as nn
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio_architecture_mutation1.patch_embed import PatchEmbedding1d
from audio_architecture_mutation1.mamba_alone_classifier import AudioMambaAloneClassifier
from audio_architecture_mutation1.metrics import aggregate_predictions


class TestMambaAloneArchitecture(unittest.TestCase):
    def test_patch_embed_shapes(self):
        batch_size = 2
        input_samples = 80000
        patch_size = 80
        patch_stride = 80
        embedding_dim = 256

        patch_layer = PatchEmbedding1d(
            patch_size=patch_size,
            patch_stride=patch_stride,
            embedding_dim=embedding_dim,
        )

        waveform = torch.randn(batch_size, 1, input_samples)
        mask = torch.ones(batch_size, input_samples)
        tokens, downsampled_mask = patch_layer(waveform, mask=mask)

        expected_tokens = input_samples // patch_stride
        self.assertEqual(tuple(tokens.shape), (batch_size, expected_tokens, embedding_dim))
        self.assertEqual(tuple(downsampled_mask.shape), (batch_size, expected_tokens))
        self.assertTrue(torch.isfinite(tokens).all())

    def test_mamba_alone_classifier_cpu_forward_backward(self):
        batch_size = 2
        input_samples = 8000
        patch_size = 80
        num_classes = 4

        model = AudioMambaAloneClassifier(
            num_classes=num_classes,
            num_mamba_blocks=2,
            mimo_rank=1,
            embedding_dim=64,
            input_samples=input_samples,
            patch_size=patch_size,
            patch_stride=patch_size,
            d_state=8,
            expand=2,
            headdim=32,
        )

        waveform = torch.randn(batch_size, 1, input_samples)
        valid_samples = torch.tensor([8000, 6400])
        labels = torch.tensor([0, 2])

        logits, embedding, shapes = model(waveform, valid_samples, return_shapes=True)

        self.assertEqual(tuple(logits.shape), (batch_size, num_classes))
        self.assertEqual(tuple(embedding.shape), (batch_size, 64))
        self.assertEqual(shapes["patch_embed"], (batch_size, 100, 64))

        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()

        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.encoder.patch_embed.proj.weight.grad)
        self.assertTrue(torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all())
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
