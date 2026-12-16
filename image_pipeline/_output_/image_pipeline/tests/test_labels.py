import unittest

from tests._setup import ROOT  # noqa: F401
from common import COPD, HEALTHY, OTHERS, PNEUMONIA
from data_prep.labels import chestxray14_class


class ChestXray14Mapping(unittest.TestCase):
    def test_no_finding_is_healthy(self):
        self.assertEqual(chestxray14_class("No Finding"), HEALTHY)

    def test_emphysema_is_copd(self):
        self.assertEqual(chestxray14_class("Emphysema"), COPD)
        self.assertEqual(chestxray14_class("Emphysema|Nodule"), COPD)

    def test_pneumonia(self):
        self.assertEqual(chestxray14_class("Pneumonia|Infiltration"), PNEUMONIA)

    def test_other_finding_is_others(self):
        self.assertEqual(chestxray14_class("Nodule"), OTHERS)
        self.assertEqual(chestxray14_class("Mass|Effusion"), OTHERS)

    def test_conflict_dropped_by_default(self):
        self.assertIsNone(chestxray14_class("Emphysema|Pneumonia"))

    def test_conflict_policies(self):
        self.assertEqual(chestxray14_class("Emphysema|Pneumonia", "copd"), COPD)
        self.assertEqual(chestxray14_class("Emphysema|Pneumonia", "pneumonia"), PNEUMONIA)

    def test_invalid_policy_raises(self):
        with self.assertRaises(ValueError):
            chestxray14_class("Nodule", "bogus")


if __name__ == "__main__":
    unittest.main()
