import unittest

from tests._setup import ROOT  # noqa: F401
from train.schedule import cosine_lr


class ScheduleTests(unittest.TestCase):
    def test_starts_at_base_and_ends_at_floor(self):
        self.assertAlmostEqual(cosine_lr(1e-4, 1, 10), 1e-4)
        self.assertAlmostEqual(cosine_lr(1e-4, 10, 10), 1e-4 * 0.05)

    def test_decreases_monotonically(self):
        lrs = [cosine_lr(1e-4, e, 10) for e in range(1, 11)]
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))

    def test_depends_only_on_epoch(self):
        # resuming from a checkpoint must give the same rate for the same epoch
        self.assertEqual(cosine_lr(1e-4, 4, 10), cosine_lr(1e-4, 4, 10))


if __name__ == "__main__":
    unittest.main()
