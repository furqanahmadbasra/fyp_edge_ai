import unittest

import numpy as np
import pandas as pd

from tests._setup import ROOT  # noqa: F401
from train.sample import balanced_val_subset, sampling_weights


class SampleTests(unittest.TestCase):
    def test_every_class_gets_equal_total_weight(self):
        labels = [0] * 900 + [1] * 30 + [2] * 60 + [3] * 300
        w = sampling_weights(labels, 4)
        totals = {c: float(w[np.asarray(labels) == c].sum()) for c in range(4)}
        for c in range(4):
            self.assertAlmostEqual(totals[c], 1.0)

    def test_missing_class_raises(self):
        with self.assertRaises(ValueError):
            sampling_weights([0, 0, 1, 2], 4)

    def test_balanced_val_subset_caps_each_class(self):
        df = pd.DataFrame({"label": [0] * 100 + [1] * 10 + [2] * 50 + [3] * 40, "split": "val"})
        sub = balanced_val_subset(df, per_class=20, seed=0)
        counts = sub["label"].value_counts().to_dict()
        self.assertEqual(counts, {0: 20, 1: 10, 2: 20, 3: 20})


if __name__ == "__main__":
    unittest.main()
