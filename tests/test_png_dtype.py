"""Regression test for mixed-width PNGs and float32 CNN input.

Run from repository root: python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from model import SpectrogramCNN
from png_train import PNGDataset, training_normalization


class PNGDtypeTest(unittest.TestCase):
    def test_mixed_widths_normalize_to_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variant = "before_preprocessing"
            cases = [("normal/rec_s001_t000_seg1_F7.png", 296, 0),
                     ("abnormal/rec2_s001_t000_seg1_F7.png", 297, 1)]
            for rel, width, _ in cases:
                path = root / variant / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                array = np.tile(np.arange(width, dtype=np.uint8), (45, 1))
                Image.fromarray(array, "L").save(path)

            rows = pd.DataFrame({"relative": [c[0] for c in cases],
                                 "label": [c[2] for c in cases]})
            mean, std, shape = training_normalization(root, variant, rows)
            dataset = PNGDataset(root, variant, rows, mean, std, shape)

            self.assertEqual(shape, (45, 296))
            x0, y0, _ = dataset[0]
            x1, y1, _ = dataset[1]
            self.assertEqual((y0, y1), (0, 1))
            self.assertEqual(x0.dtype, torch.float32)
            self.assertEqual(x1.dtype, torch.float32)
            self.assertEqual(tuple(x0.shape), (1, 45, 296))
            self.assertEqual(tuple(x1.shape), (1, 45, 296))
            model = SpectrogramCNN().eval()
            with torch.no_grad():
                logits = model(torch.stack([x0, x1]))
            self.assertEqual(tuple(logits.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
