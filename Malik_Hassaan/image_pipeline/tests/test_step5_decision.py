import unittest

from tests._setup import ROOT  # noqa: F401
from common import COPD, HEALTHY, OTHERS, PNEUMONIA
from step5_decision.decision import decide

THR = {"ood": 0.5, "class": [0.9, 0.7, 0.7]}


class Step5Decision(unittest.TestCase):
    def test_confident_healthy_accepted(self):
        self.assertEqual(decide([0.95, 0.03, 0.02], 0.1, THR), (HEALTHY, "accepted"))

    def test_healthy_below_its_higher_threshold_goes_to_others(self):
        self.assertEqual(decide([0.85, 0.10, 0.05], 0.1, THR), (OTHERS, "low_confidence"))

    def test_copd_and_pneumonia_accepted(self):
        self.assertEqual(decide([0.10, 0.80, 0.10], 0.1, THR), (COPD, "accepted"))
        self.assertEqual(decide([0.05, 0.15, 0.80], 0.1, THR), (PNEUMONIA, "accepted"))

    def test_low_confidence_everywhere_goes_to_others(self):
        self.assertEqual(decide([0.4, 0.35, 0.25], 0.1, THR), (OTHERS, "low_confidence"))

    def test_ood_overrides_confidence(self):
        self.assertEqual(decide([0.99, 0.005, 0.005], 0.8, THR), (OTHERS, "ood"))

    def test_ood_disabled_when_threshold_is_none(self):
        thr = {"ood": None, "class": [0.9, 0.7, 0.7]}
        self.assertEqual(decide([0.99, 0.005, 0.005], 0.99, thr), (HEALTHY, "accepted"))

    def test_wrong_shape_rejected(self):
        with self.assertRaises(ValueError):
            decide([0.5, 0.5], 0.1, THR)


class LoadThresholds(unittest.TestCase):
    def test_tuned_file_overrides_config_placeholders(self):
        import json
        import tempfile
        from pathlib import Path

        from step5_decision.decision import load_thresholds
        path = Path(tempfile.mkdtemp()) / "tuned.json"
        path.write_text(json.dumps({"class": [0.35, 0.65, 0.85]}))
        thr, source = load_thresholds({"ood": None, "class": [0.9, 0.7, 0.7]}, path)
        self.assertEqual(thr, {"ood": None, "class": [0.35, 0.65, 0.85]})
        self.assertEqual(source, str(path))

    def test_config_used_when_no_tuned_file(self):
        from step5_decision.decision import load_thresholds
        thr, source = load_thresholds({"ood": 0.5, "class": [0.9, 0.7, 0.7]}, tuned_path=None)
        self.assertEqual(thr, {"ood": 0.5, "class": [0.9, 0.7, 0.7]})
        self.assertIn("placeholders", source)


if __name__ == "__main__":
    unittest.main()
