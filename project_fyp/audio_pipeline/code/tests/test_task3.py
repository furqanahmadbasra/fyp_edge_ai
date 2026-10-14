import os
import unittest

import numpy as np
import torch
import torch.nn as nn

from audio.metrics import aggregate_predictions


class TestAggregationAndModel(unittest.TestCase):
    def test_aggregation_weights_source_recordings_equally(self):
        chunk_results = []
        for _ in range(9):
            chunk_results.append({
                "patient_id": "patient-1",
                "source_recording_id": "recording-a",
                "channel_id": "ch0",
                "logits": np.array([5.0, 0.0, 0.0, 0.0]),
                "label": 0,
            })
        chunk_results.append({
            "patient_id": "patient-1",
            "source_recording_id": "recording-b",
            "channel_id": "ch0",
            "logits": np.array([0.0, 10.0, 0.0, 0.0]),
            "label": 0,
        })

        y_true, y_pred, y_probs, patient_logits = aggregate_predictions(chunk_results)

        self.assertEqual(y_true.tolist(), [0])
        self.assertEqual(y_pred.tolist(), [1])
        self.assertEqual(patient_logits.shape, (1, 4))
        self.assertTrue(np.allclose(patient_logits[0], [2.5, 5.0, 0.0, 0.0]))
        self.assertAlmostEqual(float(y_probs.sum()), 1.0)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("RUN_CUDA_SMOKE") == "1",
        "Set RUN_CUDA_SMOKE=1 to run the CUDA Mamba3 integration test.",
    )
    def test_cuda_mamba_forward_backward(self):
        from audio.audio_classifier import AudioClassifier

        device = torch.device("cuda:0")
        batch_size = 2
        waveform = torch.randn(batch_size, 1, 80000, device=device)
        valid_samples = torch.tensor([80000, 59200], device=device)
        labels = torch.tensor([0, 1], device=device)

        model = AudioClassifier(
            num_classes=4, num_mamba_blocks=4, mimo_rank=1
        ).to(device)
        logits, embedding, shapes = model(
            waveform, valid_samples, return_shapes=True
        )
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        torch.cuda.synchronize(device)

        self.assertEqual(tuple(logits.shape), (batch_size, 4))
        self.assertEqual(tuple(embedding.shape), (batch_size, 256))
        self.assertEqual(shapes["projection"], (batch_size, 997, 256))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(loss))
