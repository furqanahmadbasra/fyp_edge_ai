import unittest

import numpy as np

from tests._setup import ROOT  # noqa: F401
from train.augment import augment_gray


class AugmentTests(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(0).integers(40, 200, (256, 256), dtype=np.uint8)

    def test_shape_dtype_and_size_range(self):
        out = augment_gray(self.img, np.random.default_rng(1))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.ndim, 2)
        self.assertTrue(0.89 * 256 <= out.shape[0] <= 256)
        self.assertTrue(0.89 * 256 <= out.shape[1] <= 256)

    def test_each_draw_differs(self):
        rng = np.random.default_rng(2)
        a = augment_gray(self.img, rng)
        b = augment_gray(self.img, rng)
        self.assertFalse(a.shape == b.shape and np.array_equal(a, b))

    def test_same_seed_same_result(self):
        a = augment_gray(self.img, np.random.default_rng(3))
        b = augment_gray(self.img, np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)

    def test_rejects_wrong_input(self):
        with self.assertRaises(ValueError):
            augment_gray(np.zeros((8, 8, 3), dtype=np.uint8), np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
