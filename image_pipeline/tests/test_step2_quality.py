import unittest

import numpy as np

from tests._setup import ROOT  # noqa: F401
from step2_quality.quality import quality_flags


class Step2Quality(unittest.TestCase):
    def test_normal_image_is_usable(self):
        img = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
        flags = quality_flags(img)
        self.assertFalse(flags["too_small"])
        self.assertFalse(flags["blank"])
        self.assertTrue(flags["usable"])

    def test_small_image_flagged(self):
        img = np.random.default_rng(1).integers(0, 255, (100, 300), dtype=np.uint8)
        flags = quality_flags(img)
        self.assertTrue(flags["too_small"])
        self.assertFalse(flags["usable"])

    def test_blank_image_flagged(self):
        img = np.full((300, 300), 128, dtype=np.uint8)
        flags = quality_flags(img)
        self.assertTrue(flags["blank"])
        self.assertFalse(flags["usable"])

    def test_wrong_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            quality_flags(np.zeros((10, 10, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
