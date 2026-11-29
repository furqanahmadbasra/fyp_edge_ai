import unittest

import numpy as np

from tests._setup import ROOT  # noqa: F401
from step3_preprocess.preprocess import preprocess


class Step3Preprocess(unittest.TestCase):
    def test_output_shape_dtype_and_range(self):
        img = np.random.default_rng(0).integers(0, 255, (512, 384), dtype=np.uint8)
        x = preprocess(img, size=224)
        self.assertEqual(x.shape, (1, 224, 224))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(float(x.min()), -1.0 - 1e-6)
        self.assertLessEqual(float(x.max()), 1.0 + 1e-6)

    def test_custom_size(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        self.assertEqual(preprocess(img, size=64).shape, (1, 64, 64))

    def test_wrong_dtype_rejected(self):
        with self.assertRaises(ValueError):
            preprocess(np.zeros((10, 10), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
