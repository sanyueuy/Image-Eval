import unittest

import numpy as np
from PIL import Image

from image_eval import compare, corr, landmarks, structure


class Tests(unittest.TestCase):
    def test_identity_and_change(self):
        a = Image.new("RGB", (64, 48), "white")
        a.paste((200, 30, 12), (3, 8, 20, 33))
        self.assertAlmostEqual(compare(a, a)["edge_correlation"], 1)
        b = a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        scores = compare(a, b)
        self.assertAlmostEqual(scores["color_overlap"], 1)
        self.assertLess(scores["edge_correlation"], 0.2)
        self.assertGreater(scores["rgb_mae"], 0)

    def test_undefined(self):
        self.assertIsNone(corr([1, 1], [1, 2]))
        self.assertAlmostEqual(corr([1, 2], [3, 1]), -1)
        self.assertIsNone(landmarks([[0, 0, 0.1]], [[1, 1, 1]])["mean_distance"])
        with self.assertRaises(ValueError):
            landmarks([[0, 2, 0.5]], [[1, 1, 1]])

    def test_structure(self):
        x = np.array([[1, 2], [3, 5], [1, 0]])
        self.assertAlmostEqual(structure(x, 3 * x), 1)
        self.assertLess(structure(x, x[::-1]), 1)
        self.assertAlmostEqual(landmarks([[0, 0, 0.5]], [[0.3, 0.4, 1]])["mean_distance"], 0.5)
