import unittest

from tests._setup import ROOT  # noqa: F401
from train.weights import compute_class_weights


class WeightsTests(unittest.TestCase):
    def test_inverse_frequency(self):
        # 8 of class 0, 2 of class 1 -> sqrt(N/(K*n)): sqrt(10/16) and sqrt(10/4)
        w = compute_class_weights([0] * 8 + [1] * 2, 2)
        self.assertAlmostEqual(float(w[0]), 0.625 ** 0.5)
        self.assertAlmostEqual(float(w[1]), 2.5 ** 0.5)

    def test_rare_class_gets_larger_weight(self):
        w = compute_class_weights([0] * 90 + [1] * 5 + [2] * 5, 3)
        self.assertGreater(w[1], w[0])
        self.assertGreater(w[2], w[0])

    def test_missing_class_raises(self):
        with self.assertRaises(ValueError):
            compute_class_weights([0, 0, 1], 3)


if __name__ == "__main__":
    unittest.main()
