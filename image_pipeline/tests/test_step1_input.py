import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests._setup import ROOT  # noqa: F401
from step1_input.input import load_gray


class Step1Input(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_grey_png_is_read_unchanged(self):
        arr = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        p = self.dir / "grey.png"
        cv2.imwrite(str(p), arr)
        out = load_gray(str(p))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (64, 64))
        np.testing.assert_array_equal(out, arr)

    def test_colour_image_becomes_greyscale(self):
        bgr = np.zeros((32, 32, 3), dtype=np.uint8)
        bgr[..., 2] = 255
        p = self.dir / "colour.png"
        cv2.imwrite(str(p), bgr)
        self.assertEqual(load_gray(str(p)).shape, (32, 32))

    def test_16_bit_png_is_scaled_to_8_bit(self):
        arr = np.zeros((16, 16), dtype=np.uint16)
        arr[:8] = 65535
        p = self.dir / "deep.png"
        cv2.imwrite(str(p), arr)
        out = load_gray(str(p))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0]), 255)
        self.assertEqual(int(out[15, 0]), 0)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_gray(str(self.dir / "nope.png"))

    def test_dicom_extension_is_rejected(self):
        p = self.dir / "scan.dcm"
        p.write_bytes(b"not really dicom")
        with self.assertRaises(ValueError):
            load_gray(str(p))

    def test_corrupt_png_raises(self):
        p = self.dir / "broken.png"
        p.write_bytes(b"this is not a png")
        with self.assertRaises(ValueError):
            load_gray(str(p))


if __name__ == "__main__":
    unittest.main()
