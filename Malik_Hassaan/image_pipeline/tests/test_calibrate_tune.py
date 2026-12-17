import unittest

import numpy as np

from tests._setup import ROOT  # noqa: F401
from train.calibrate import apply_temperature, fit_temperature
from train.tune import decide_all, search


class CalibrateTests(unittest.TestCase):
    def test_argmax_unchanged_by_temperature(self):
        P = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
        for T in (0.5, 1.0, 3.0):
            Q = apply_temperature(P, T)
            np.testing.assert_array_equal(Q.argmax(1), P.argmax(1))
            np.testing.assert_allclose(Q.sum(1), 1.0)

    def test_overconfident_model_gets_T_above_one(self):
        rng = np.random.default_rng(0)
        n = 600
        y = rng.integers(0, 3, n)
        # wrong 40% of the time, but always claims 0.99 confidence
        pred = np.where(rng.random(n) < 0.6, y, (y + 1) % 3)
        P = np.full((n, 3), 0.005)
        P[np.arange(n), pred] = 0.99
        self.assertGreater(fit_temperature(P, y), 1.0)

    def test_others_rows_ignored_in_fit(self):
        P = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
        y = np.array([0, 1, 3])
        self.assertTrue(np.isfinite(fit_temperature(P, y)))


class TuneTests(unittest.TestCase):
    def test_decide_all_refers_low_confidence(self):
        P = np.array([[0.95, 0.03, 0.02], [0.5, 0.3, 0.2]])
        thr = np.array([0.9, 0.7, 0.7])
        np.testing.assert_array_equal(decide_all(P, thr), [0, 3])

    def test_search_respects_referral_cap(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 300)
        P = rng.dirichlet([1, 1, 1], 300)
        best, _ = search(P, y, max_referral=0.30, min_healthy_sens=0.0,
                         grid=np.array([0.4, 0.6, 0.8]))
        self.assertLessEqual(best.referral, 0.30 + 1e-9)


if __name__ == "__main__":
    unittest.main()
