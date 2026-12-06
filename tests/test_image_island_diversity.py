"""Contracts for the stage 09 geometry, camera and held-out RGB style."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from heightmap_image.data import load_records
from heightmap_image.island_diversity import MIXED_RECIPE, PAIRED_CAMERA
from heightmap_image.rendering import STYLES, render_heightfield, screenprint_rgb
from heightmap_image.synthetic import _procedural_terrains, _style_seed, generate_dataset


class IslandDiversityTests(unittest.TestCase):
    def test_strata_cross_recipes_and_footprints_inside_each_split(self):
        terrains = _procedural_terrains(36, 64, 73, 1024, geometry_recipe=MIXED_RECIPE,
                                         split_counts={"train": 12, "val": 12, "test": 12})
        for split in ("train", "val", "test"):
            rows = [t for t in terrains if t["split"] == split]
            groups = Counter((t["source"]["base_geometry_recipe"], t["source"]["land_fraction_bin"]) for t in rows)
            self.assertEqual(len(groups), 6)
            self.assertEqual(set(groups.values()), {2})
            for terrain in rows:
                source, h = terrain["source"], terrain["height_m"]
                self.assertAlmostEqual(source["land_fraction"], (h >= 0).mean())
                self.assertLess(abs(source["requested_land_fraction"] - source["land_fraction"]), .006)
                self.assertAlmostEqual(terrain["water_level_m"], 0.)

    def test_near_far_and_screenprint_have_paired_targets_and_lighting(self):
        self.assertNotIn("screenprint", STYLES)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = dict(terrain_count=3, height_size=32, image_size=24, seed=4042, views=4,
                           styles=("screenprint", "natural"), geometry_recipe=MIXED_RECIPE, camera_recipe=PAIRED_CAMERA)
            generate_dataset(root, **options)
            self.assertTrue(generate_dataset(root, **options)["reused"])
            rows = load_records(root, "val")
            lookup = {(r["view_id"], r["style_id"]):r for r in rows}
            for pair in range(2):
                near, far = [lookup[(view, "natural")] for view in (2*pair, 2*pair+1)]
                self.assertEqual(near["height_sha256"], far["height_sha256"])
                self.assertEqual(near["height_path"], far["height_path"])
                self.assertNotEqual(near["rgb_sha256"], far["rgb_sha256"])
                for k in ("K", "elevation_deg", "target_height_m", "source_yaw_quadrants", "camera_pair_id"):
                    self.assertEqual(near["camera"][k], far["camera"][k])
                self.assertEqual([r["camera"]["distance_role"] for r in (near, far)], ["near","far"])
                self.assertLess(near["camera"]["distance_factor"], far["camera"]["distance_factor"])
                seed = _style_seed(4042, near["terrain_id"], 2*pair, "natural", PAIRED_CAMERA)
                for row in (near, far):
                    ink = lookup[(row["view_id"], "screenprint")]
                    self.assertEqual(ink["aux_sha256"], row["aux_sha256"])
                    rgb = np.asarray(Image.open(root / row["rgb_path"]))
                    np.testing.assert_array_equal(np.asarray(Image.open(root / ink["rgb_path"])), screenprint_rgb(rgb))
                    with np.load(root / row["height_path"]) as data:
                        expected = render_heightfield(data["height_m"], row["extent_m"], row["camera"],
                                                      style="natural", seed=seed, water_level_m=0.)
                    np.testing.assert_array_equal(rgb, expected["rgb"])
            with self.assertRaisesRegex(ValueError, "another generation recipe"):
                generate_dataset(root, **options, land_fraction_range=(.22, .54))

    def test_invalid_recipe_inputs_fail_before_writing(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "data"
            with self.assertRaisesRegex(ValueError, "land_fraction_range"):
                generate_dataset(out, geometry_recipe="legacy", land_fraction_range=(.2, .5))
            with self.assertRaisesRegex(ValueError, "even"):
                generate_dataset(out, camera_recipe=PAIRED_CAMERA, views=3)
            self.assertFalse(out.exists())
