import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tests._setup import ROOT  # noqa: F401
from common import COPD, HEALTHY, OTHERS, PNEUMONIA
from data_prep.manifest import (
    assign_patient_splits,
    chestxray14_manifest,
    kermany_manifest,
    tbx11k_manifest,
)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _touch(self, p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")

    def test_chestxray14_rows_and_drops(self):
        csv = self.tmp / "Data_Entry.csv"
        pd.DataFrame({
            "Image Index": ["a.png", "b.png", "c.png", "d.png"],
            "Finding Labels": ["No Finding", "Emphysema", "Emphysema|Pneumonia", "Nodule"],
            "Patient ID": [1, 2, 3, 4],
        }).to_csv(csv, index=False)
        df = chestxray14_manifest(csv, "/imgs")
        self.assertEqual(len(df), 3)  # the Emphysema|Pneumonia row is dropped
        self.assertEqual(sorted(df["label"].tolist()), sorted([HEALTHY, COPD, OTHERS]))

    def test_kermany_skips_oct(self):
        root = self.tmp / "kermany"
        self._touch(root / "ChestXRay2017/chest_xray/train/NORMAL/person1_virus_1.jpeg")
        self._touch(root / "ChestXRay2017/chest_xray/train/PNEUMONIA/person2_bacteria_1.jpeg")
        self._touch(root / "OCT2017/OCT2017/train/NORMAL/retina_1.jpeg")
        df = kermany_manifest(root)
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["label"]), {HEALTHY, PNEUMONIA})
        self.assertNotIn("retina", " ".join(df["path"]))

    def test_kermany_normal_images_of_one_patient_share_a_group(self):
        from data_prep.manifest import kermany_patient_id
        self.assertEqual(kermany_patient_id("IM-0115-0001.jpeg"), kermany_patient_id("IM-0115-0002.jpeg"))
        self.assertEqual(kermany_patient_id("NORMAL2-IM-0381-0001.jpeg"), "im0381")
        self.assertNotEqual(kermany_patient_id("IM-0115-0001.jpeg"), kermany_patient_id("IM-0116-0001.jpeg"))
        self.assertEqual(kermany_patient_id("person7_bacteria_21.jpeg"), "person7")
        root = self.tmp / "k2"
        self._touch(root / "chest_xray/train/NORMAL/IM-0001-0001.jpeg")
        self._touch(root / "chest_xray/test/NORMAL/IM-0001-0002.jpeg")
        df = kermany_manifest(root)
        self.assertEqual(df["group_id"].nunique(), 1)

    def test_tbx11k_folder_mapping(self):
        root = self.tmp / "tbx"
        self._touch(root / "health/h1.png")
        self._touch(root / "sick/s1.png")
        self._touch(root / "tb/t1.png")
        counts = tbx11k_manifest(root)["label"].value_counts().to_dict()
        self.assertEqual(counts, {HEALTHY: 1, OTHERS: 2})

    def test_patient_split_has_no_leakage(self):
        rows = []
        for pid in range(60):
            label = [HEALTHY, COPD, PNEUMONIA][pid % 3]
            for _ in range(2 if pid % 2 == 0 else 1):
                rows.append({"path": f"p{pid}.png", "dataset": "chestxray14",
                             "group_id": str(pid), "source_label": "x", "label": label})
        df = assign_patient_splits(pd.DataFrame(rows), n_splits=5, seed=0)
        self.assertEqual(set(df["split"]), {"train", "val", "test"})
        self.assertTrue((df.groupby("group_id")["split"].nunique() == 1).all())


if __name__ == "__main__":
    unittest.main()
