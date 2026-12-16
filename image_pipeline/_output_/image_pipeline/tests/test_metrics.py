import unittest

from tests._setup import ROOT  # noqa: F401
from train.metrics import report


class MetricsTests(unittest.TestCase):
    # Worked example. Decisions: 3 = Others (referred).
    #   class 0: 1 correct, 1 referred            -> sensitivity 0.5
    #   class 1: 2 correct                        -> sensitivity 1.0
    #   class 2: 1 correct, 1 predicted as 0      -> sensitivity 0.5
    #   referral rate 1/6; accuracy on kept 4/5; macro-F1 (0.5 + 1.0 + 0.667) / 3
    Y = [0, 0, 1, 1, 2, 2]
    D = [0, 3, 1, 1, 2, 0]

    def test_sensitivity(self):
        r = report(self.Y, self.D)
        self.assertAlmostEqual(r["per_class"][0]["sensitivity"], 0.5)
        self.assertAlmostEqual(r["per_class"][1]["sensitivity"], 1.0)
        self.assertAlmostEqual(r["per_class"][2]["sensitivity"], 0.5)

    def test_referral_and_accuracy_on_kept(self):
        r = report(self.Y, self.D)
        self.assertAlmostEqual(r["referral_rate"], 1 / 6)
        self.assertAlmostEqual(r["accuracy_on_kept"], 0.8)

    def test_two_macro_f1_numbers_are_different_things(self):
        # Others is class 3 and is predicted correctly here: only the 4-class number sees it.
        r = report([0, 1, 2, 3, 3], [0, 1, 2, 3, 0])
        self.assertAlmostEqual(r["macro_f1_disease"], (2 / 3 + 1.0 + 1.0) / 3, places=4)
        self.assertAlmostEqual(r["macro_f1_4class"], (2 / 3 + 1.0 + 1.0 + 2 / 3) / 4, places=4)
        self.assertAlmostEqual(r["predicted_others_rate"], 0.2)

    def test_auroc_one_vs_rest(self):
        import numpy as np
        y = [0, 0, 1, 1, 2, 2, 3, 3]
        probs = np.eye(4)[y] * 0.8 + 0.05
        r = report(y, probs.argmax(1), probs)
        self.assertTrue(all(abs(v - 1.0) < 1e-9 for v in r["auroc"].values()))

    def test_macro_f1(self):
        r = report(self.Y, self.D)
        self.assertAlmostEqual(r["macro_f1_disease"], (0.5 + 1.0 + 2 * 0.5 / 1.5) / 3, places=4)


if __name__ == "__main__":
    unittest.main()
