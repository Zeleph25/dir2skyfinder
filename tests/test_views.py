import unittest

import numpy as np
from PIL import Image

from extract import FILL, SIZE, prepare


class ViewTests(unittest.TestCase):
    def test_complementary_masks(self):
        image = Image.new("RGB", (200, 100), (255, 0, 0))
        mask = Image.new("1", (200, 100))
        mask.paste(255, (0, 0, 200, 50))
        full, sky, ground = prepare(image, mask)
        self.assertEqual(full.shape, (SIZE, SIZE, 3))
        np.testing.assert_array_equal(sky[0, 0], full[0, 0])
        np.testing.assert_array_equal(sky[-1, 0], FILL)
        np.testing.assert_array_equal(ground[0, 0], FILL)
        np.testing.assert_array_equal(ground[-1, 0], full[-1, 0])

    def test_text_margins_removed(self):
        a = Image.new("RGB", (100, 100), "black")
        a.paste("white", (0, 0, 100, 9))
        a.paste("white", (0, 91, 100, 100))
        self.assertEqual(prepare(a, Image.new("1", a.size))[0].max(), 0)

