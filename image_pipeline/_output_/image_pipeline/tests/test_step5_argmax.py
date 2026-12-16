import unittest

from tests._setup import ROOT  # noqa: F401
from step5_decision.decision import decide_argmax


class ArgmaxDecisionTests(unittest.TestCase):
    def test_highest_probability_wins(self):
        self.assertEqual(decide_argmax([0.1, 0.2, 0.3, 0.4]), (3, "argmax"))
        self.assertEqual(decide_argmax([0.7, 0.1, 0.1, 0.1]), (0, "argmax"))

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            decide_argmax([0.5, 0.5, 0.0])


if __name__ == "__main__":
    unittest.main()
