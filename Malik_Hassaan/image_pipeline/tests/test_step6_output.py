import unittest

from tests._setup import ROOT  # noqa: F401
from step6_output.output import build_result, to_dict

Z = [0.1] * 256
QUALITY = {"too_small": False, "blank": False, "usable": True}


class Step6Output(unittest.TestCase):
    def test_valid_result(self):
        r = build_result(Z, [0.7, 0.2, 0.1], 0.05, 0, "accepted", QUALITY)
        d = to_dict(r)
        self.assertEqual(len(d["z_img"]), 256)
        self.assertEqual(d["decision_name"], "Healthy")
        self.assertEqual(d["reason"], "accepted")

    def test_others_name(self):
        r = build_result(Z, [0.4, 0.35, 0.25], 0.0, 3, "low_confidence", QUALITY)
        self.assertEqual(r.decision_name, "Others")

    def test_wrong_embedding_size_rejected(self):
        with self.assertRaises(ValueError):
            build_result([0.1] * 10, [0.7, 0.2, 0.1], 0.0, 0, "accepted", QUALITY)

    def test_probabilities_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            build_result(Z, [0.7, 0.2, 0.3], 0.0, 0, "accepted", QUALITY)


if __name__ == "__main__":
    unittest.main()
