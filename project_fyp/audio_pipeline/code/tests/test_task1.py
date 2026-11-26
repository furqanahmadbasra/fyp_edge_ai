import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from audio.dataset import (
    AudioChunkDataset,
    shift_audio_without_wrap,
    source_recording_id_from_filename,
)
from audio.metrics import patient_balanced_chunk_weights


class TestAudioInputPipeline(unittest.TestCase):
    def test_patient_balanced_weights_are_independent_of_chunk_count(self):
        records = []
        for label in range(4):
            for patient_index, chunk_count in enumerate((1, 3)):
                patient_id = f"{label}-{patient_index}"
                records.extend(
                    {"patient_id": patient_id, "label": label}
                    for _ in range(chunk_count)
                )

        metadata = pd.DataFrame(records)
        weights = patient_balanced_chunk_weights(metadata)
        patient_weight_sum = (
            pd.DataFrame({"patient_id": metadata["patient_id"], "weight": weights})
            .groupby("patient_id")["weight"]
            .sum()
        )

        self.assertTrue(np.allclose(patient_weight_sum, patient_weight_sum.iloc[0]))
        self.assertAlmostEqual(float(weights.mean()), 1.0)

    def test_shift_does_not_wrap_and_preserves_padding(self):
        waveform = torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.0, 0.0]])

        shifted_right = shift_audio_without_wrap(waveform.clone(), 4, 1)
        shifted_left = shift_audio_without_wrap(waveform.clone(), 4, -1)

        self.assertTrue(torch.equal(
            shifted_right, torch.tensor([[0.0, 1.0, 2.0, 3.0, 0.0, 0.0]])
        ))
        self.assertTrue(torch.equal(
            shifted_left, torch.tensor([[2.0, 3.0, 4.0, 0.0, 0.0, 0.0]])
        ))

    def test_source_recording_id_retains_recording_signature(self):
        filename = "101_1b1_Al_mc_AKGC417L_ch2_chunk004.wav"

        self.assertEqual(
            source_recording_id_from_filename(filename),
            "101_1b1_Al_mc_AKGC417L",
        )

    def test_dataset_reads_header_and_returns_recording_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            filename = "101_1b1_Al_sc_Meditron_ch0_chunk000.wav"
            split_dir = root / "validation"
            split_dir.mkdir()
            samples = np.zeros(80000, dtype=np.float32)
            samples[:12000] = 0.25
            sf.write(split_dir / filename, samples, 16000, subtype="FLOAT")

            metadata_path = root / "metadata.csv"
            pd.DataFrame([{
                "filename": filename,
                "patient_id": "101",
                "recording_id": "1b1",
                "channel_id": "ch0",
                "label": 0,
                "split": "validation",
                "chunk_id": 0,
                "valid_samples": 12000,
            }]).to_csv(metadata_path, index=False)

            dataset = AudioChunkDataset(metadata_path, root, split="validation")
            item = dataset[0]

            self.assertEqual(tuple(item["waveform"].shape), (1, 80000))
            self.assertEqual(item["waveform"].dtype, torch.float32)
            self.assertEqual(item["valid_samples"], 12000)
            self.assertEqual(
                item["source_recording_id"], "101_1b1_Al_sc_Meditron"
            )
            self.assertEqual(torch.count_nonzero(item["waveform"][:, 12000:]), 0)
            self.assertEqual(tuple(item["concept_target"].shape), (2,))
            self.assertEqual(float(item["concept_mask"].item()), 1.0)

    def test_dampened_capped_sampler_preserves_class_parity(self):
        from audio.metrics import calibrate_pneumonia_threshold

        records = []
        # Class 0 has 1 patient with 2 chunks & 1 patient with 200 chunks (100x disparity)
        records.extend({"patient_id": "H0", "label": 0} for _ in range(2))
        records.extend({"patient_id": "H1", "label": 0} for _ in range(200))
        records.extend({"patient_id": "C0", "label": 1} for _ in range(50))
        records.extend({"patient_id": "P0", "label": 2} for _ in range(4))
        df = pd.DataFrame(records)

        w = patient_balanced_chunk_weights(
            df, num_classes=3, dampen_power=0.5, max_patient_ratio=8.0
        )
        df["w"] = w
        class_shares = df.groupby("label")["w"].sum() / df["w"].sum()
        self.assertTrue(np.allclose(class_shares.to_numpy(), [1/3, 1/3, 1/3], atol=1e-4))
        h_weights = df[df["label"] == 0]["w"]
        self.assertLessEqual(float(h_weights.max() / h_weights.min()), 8.0 + 1e-4)

        yt = np.array([0, 0, 1, 1, 2, 2])
        yp = np.array([
            [0.8, 0.1, 0.1], [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1], [0.1, 0.7, 0.2],
            [0.4, 0.3, 0.3], [0.2, 0.4, 0.4],
        ])
        tau_star, m_cal = calibrate_pneumonia_threshold(yt, yp, num_classes=3)
        self.assertTrue(0.21 <= tau_star <= 0.30)
        self.assertAlmostEqual(m_cal["macro_f1"], 1.0)
