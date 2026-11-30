"""Pure RGB perturbation checks; no Torch, weights, renderer or network."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from heightmap_image.domain_eval import STYLE_TRANSFORMS, external_style_transforms


class AppearanceShiftTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.rgb = rng.integers(0, 256, size=(31, 47, 3), dtype=np.uint8)

    def test_all_modes_preserve_geometry_dtype_and_input(self):
        before = self.rgb.copy()
        for mode in STYLE_TRANSFORMS:
            result = external_style_transforms(self.rgb, mode)
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(result.size, (47, 31))
            self.assertEqual(np.asarray(result).dtype, np.uint8)
            self.assertGreater(np.abs(np.asarray(result).astype(float)-self.rgb).mean(), 1.)
            np.testing.assert_array_equal(self.rgb, before)

    def test_transforms_are_deterministic_across_input_representations(self):
        image = Image.fromarray(self.rgb)
        for mode in STYLE_TRANSFORMS:
            expected = np.asarray(external_style_transforms(self.rgb, mode))
            np.testing.assert_array_equal(expected, external_style_transforms(self.rgb, mode))
            np.testing.assert_array_equal(expected, external_style_transforms(image, mode))
            np.testing.assert_array_equal(expected, external_style_transforms(self.rgb.astype(float)/255., mode))
        np.testing.assert_array_equal(np.asarray(image), self.rgb)

    def test_posterization_changes_only_per_pixel_channels(self):
        result = np.asarray(external_style_transforms(self.rgb, "posterize"))
        np.testing.assert_array_equal(result, self.rgb & np.uint8(224))

    def test_grayscale_preserves_per_pixel_luminance_locations(self):
        result = np.asarray(external_style_transforms(self.rgb, "grayscale"))
        np.testing.assert_array_equal(result[..., 0], result[..., 1])
        np.testing.assert_array_equal(result[..., 1], result[..., 2])
        marker = np.zeros((21, 33, 3), dtype=np.uint8)
        marker[3:7, 22:29] = 255
        shifted = np.asarray(external_style_transforms(marker, "grayscale"))
        np.testing.assert_array_equal(shifted[..., 0] > 0, marker[..., 0] > 0)

    def test_fog_is_an_explicit_vertical_veil_not_depth_supervision(self):
        black = np.zeros((20, 20, 3), dtype=np.uint8)
        result = np.asarray(external_style_transforms(black, "fog"))
        self.assertGreater(result[0].mean(), result[-1].mean())
        np.testing.assert_array_equal(result[:, 0], result[:, -1])

    def test_unknown_mode_and_invalid_arrays_rejected(self):
        with self.assertRaises(ValueError):
            external_style_transforms(self.rgb, "arbitrary_ai_style")
        for invalid in (np.zeros((10, 10)), np.full((10, 10, 3), np.nan), np.ones((10, 10, 3))*2):
            with self.assertRaises(ValueError):
                external_style_transforms(invalid)


if __name__ == "__main__":
    unittest.main()
