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

    def test_macro_f1(self):
        r = report(self.Y, self.D)
        self.assertAlmostEqual(r["macro_f1_disease"], (0.5 + 1.0 + 2 * 0.5 / 1.5) / 3, places=4)


if __name__ == "__main__":
    unittest.main()
