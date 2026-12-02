"""Continuous island topology, camera coverage and controlled grid ablations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy.ndimage import binary_propagation, map_coordinates

from heightmap_image.data import audit_dataset, load_records, load_numpy_sample, sha256_file
from heightmap_image.geometry import grid_world, project_points
from heightmap_image.multires import derive_resolution_dataset, resample_height_grid
from heightmap_image.rendering import render_heightfield, render_heightfield_styles
from heightmap_image.synthetic import _overview_camera, generate_dataset, procedural_heightmap
from heightmap_image.terrain_shapes import (LAYOUTS, coast_signed_distance, descriptor_sha256,
                                           height_from_descriptor, island_descriptor, island_heightmap)


class ContinuousIslandTests(unittest.TestCase):
    def test_same_descriptor_samples_exactly_at_shared_world_nodes(self):
        descriptor = island_descriptor(seed=93, family="lake_cliffs", layout="deep_bay")
        coarse = height_from_descriptor(descriptor, 33)
        fine = height_from_descriptor(descriptor, 129)
        np.testing.assert_array_equal(coarse, fine[::4, ::4])
        self.assertEqual(descriptor_sha256(descriptor), descriptor_sha256(island_descriptor(
            seed=93, family="lake_cliffs", layout="deep_bay")))

    def test_native_detail_is_not_interpolation_of_a_coarse_map(self):
        descriptor = island_descriptor(seed=93, family="canyon", layout="fjord")
        coarse, fine = (height_from_descriptor(descriptor, n) for n in (32, 128))
        row, col = np.meshgrid(np.linspace(0., 31., 128), np.linspace(0., 31., 128), indexing="ij")
        enlarged = map_coordinates(coarse, [row, col], order=1, mode="nearest", prefilter=False)
        self.assertGreater(float(np.sqrt(np.square(fine-enlarged).mean())), 1.)

    def test_deep_bay_has_a_water_path_to_the_open_sea(self):
        for seed in (3, 17, 93, 102):
            descriptor = island_descriptor(seed=seed, layout="deep_bay")
            angle = descriptor["rotation_rad"]
            u, v = np.full(200, .21), np.linspace(-1.1, -.25, 200)
            x = u*np.cos(angle)-v*np.sin(angle)+descriptor["offset"][0]
            z = u*np.sin(angle)+v*np.cos(angle)+descriptor["offset"][1]
            self.assertTrue(np.all(coast_signed_distance(descriptor, x, z) < 0.))

    def test_lake_cliffs_include_enclosed_water_distinct_from_ocean(self):
        height = island_heightmap(128, seed=93, family="lake_cliffs", layout="deep_bay")
        water = height < 0.
        border = np.zeros_like(water)
        border[[0, -1], :] = water[[0, -1], :]
        border[:, [0, -1]] = water[:, [0, -1]]
        ocean = binary_propagation(border, mask=water)
        self.assertGreater(int((water & ~ocean).sum()), 20)
        self.assertTrue(water[[0, -1], :].all())
        self.assertTrue(water[:, [0, -1]].all())

    def test_layouts_are_distinct_and_remain_finite_bounded_islands(self):
        hashes = set()
        for layout in LAYOUTS:
            height = island_heightmap(64, seed=31, layout=layout)
            self.assertTrue(np.isfinite(height).all())
            self.assertLess(float((height >= 0).mean()), .75)
            self.assertGreater(float((height >= 0).mean()), .10)
            self.assertTrue((height[[0, -1], :] < 0).all())
            self.assertTrue((height[:, [0, -1]] < 0).all())
            hashes.add(hashlib.sha256((height >= 0).tobytes()).hexdigest())
        self.assertEqual(len(hashes), len(LAYOUTS))

    def test_overview_camera_includes_the_entire_positive_land_extent(self):
        height = island_heightmap(64, seed=93, family="plateau", layout="peninsula")
        for view, bounds in ((0, (25, 45)), (1, (45, 65)), (2, (67, 85))):
            camera = _overview_camera(height, 1024., 64, np.random.default_rng(93), view)
            uv, depth = project_points(grid_world(height, 1024.)[height >= 0], camera)
            self.assertGreaterEqual(camera["elevation_deg"], bounds[0])
            self.assertLessEqual(camera["elevation_deg"], bounds[1])
            self.assertTrue((depth > camera["near_m"]).all())
            self.assertTrue((uv >= .035*64).all())
            self.assertTrue((uv <= 63-.035*64).all())

    def test_shared_style_geometry_matches_independent_renderer_bytes(self):
        height = island_heightmap(24, seed=73, family="lake_cliffs", layout="fjord")
        camera = _overview_camera(height, 500., 32, np.random.default_rng(1), 2)
        seeds = {"natural": 3, "toon": 8, "clay": 10}
        shared = render_heightfield_styles(height, 500., camera, style_seeds=seeds, water_level_m=0.)
        for style, seed in seeds.items():
            ordinary = render_heightfield(height, 500., camera, style=style, seed=seed, water_level_m=0.)
            for key in ordinary:
                np.testing.assert_array_equal(ordinary[key], shared[style][key], err_msg=f"{style}/{key}")

    def test_legacy_default_and_optin_acceleration_have_identical_fingerprints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = dict(terrain_count=3, height_size=16, image_size=24,
                views=2, styles=("natural", "toon", "clay"), seed=83, extent_m=300.)
            report = generate_dataset(root/"default", **options)
            fast = generate_dataset(root/"fast", **options, reuse_style_geometry=True)
            self.assertEqual(report["fingerprint"], fast["fingerprint"])
            recipe = json.loads((root/"default"/"dataset.json").read_text())["generation_config"]
            self.assertNotIn("geometry_recipe", recipe)
            self.assertNotIn("camera_recipe", recipe)
            self.assertNotIn("split_counts", recipe)
            self.assertNotIn("render_workers", recipe)


class ResolutionDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root_temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.root_temp.name)/"native"
        cls.kwargs = dict(terrain_count=6, height_size=32, image_size=32, views=3,
                          styles=("natural", "toon"), seed=83, extent_m=300.,
                          geometry_recipe="islands_v2", camera_recipe="overview_v2")
        cls.events = []
        generate_dataset(cls.source, **cls.kwargs, progress_callback=cls.events.append)

    @classmethod
    def tearDownClass(cls):
        cls.root_temp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name)/"derived"

    def tearDown(self):
        self.temp.cleanup()

    def test_node_resampling_preserves_endpoints_plane_and_missing_support(self):
        z, x = np.meshgrid(np.linspace(1., -1., 33), np.linspace(-1., 1., 33), indexing="ij")
        source = (4*x+7*z+13).astype(np.float32)
        derived, valid = resample_height_grid(source, np.ones_like(source, bool), 16)
        zz, xx = np.meshgrid(np.linspace(1., -1., 16), np.linspace(-1., 1., 16), indexing="ij")
        np.testing.assert_allclose(derived, 4*xx+7*zz+13, atol=1e-6)
        np.testing.assert_array_equal(derived[[0, -1]][:, [0, -1]], source[[0, -1]][:, [0, -1]])
        self.assertTrue(valid.all())
        source[0, 0] = np.nan
        valid_source = np.isfinite(source)
        missing, valid = resample_height_grid(source, valid_source, 16)
        self.assertFalse(valid[0, 0])
        self.assertTrue(np.isfinite(missing).all())

    def test_rgb_cameras_splits_and_image_depths_are_identical_across_grids(self):
        result = derive_resolution_dataset(self.source, self.output, height_size=16)
        self.assertEqual(result["height_size"], 16)
        originals, derived = load_records(self.source), load_records(self.output)
        for a, b in zip(originals, derived):
            for key in ("sample_id", "terrain_id", "group_id", "split", "view_id", "camera", "rgb_sha256"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["source"]["geometry_descriptor_sha256"], b["source"]["geometry_descriptor_sha256"])
            self.assertAlmostEqual(b["spacing_m"]*15, a["extent_m"])
        a, b = load_numpy_sample(self.source, originals[0]), load_numpy_sample(self.output, derived[0])
        for key in ("image", "terrain_depth", "scene_depth", "image_water_mask", "image_ground_mask"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(b["water_mask"], b["height_m"] < 0.)
        self.assertFalse((b["visible_mask"] & b["water_mask"]).any())

    def test_normalization_is_refitted_on_unique_resampled_train_terrains(self):
        derive_resolution_dataset(self.source, self.output, height_size=16)
        norm = json.loads((self.output/"normalization.json").read_text())
        unique = {}
        for row in load_records(self.output, "train"):
            if row["terrain_id"] not in unique:
                unique[row["terrain_id"]] = load_numpy_sample(self.output, row)["height_m"].astype(np.float64)
        values = np.concatenate([x.ravel() for x in unique.values()])
        self.assertEqual(norm["pixel_count"], len(unique)*16*16)
        self.assertAlmostEqual(norm["mean_m"], values.mean(), places=10)
        self.assertAlmostEqual(norm["std_m"], values.std(), places=10)
        self.assertEqual(set(norm["terrain_ids"]), set(unique))

    def test_master_geometry_hash_stable_under_view_rotations(self):
        derive_resolution_dataset(self.source, self.output, height_size=16)
        groups = {}
        for row in load_records(self.output):
            groups.setdefault(row["terrain_id"], set()).add(row["source"]["master_geometry_sha256"])
        self.assertTrue(all(len(hashes) == 1 for hashes in groups.values()))

    def test_resolution_cache_is_verified_and_changed_recipe_rejected(self):
        first = derive_resolution_dataset(self.source, self.output, height_size=16)
        before = (self.output/"manifest.jsonl").stat().st_mtime_ns
        events = []
        again = derive_resolution_dataset(self.source, self.output, height_size=16, progress_callback=events.append)
        self.assertTrue(again["reused"])
        self.assertTrue(events[-1]["reused"])
        self.assertEqual(first["fingerprint"], again["fingerprint"])
        self.assertEqual(before, (self.output/"manifest.jsonl").stat().st_mtime_ns)
        with self.assertRaisesRegex(ValueError, "another resolution recipe"):
            derive_resolution_dataset(self.source, self.output, height_size=24)
        row = load_records(self.output)[0]
        (self.output/row["rgb_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            derive_resolution_dataset(self.source, self.output, height_size=16)

    def test_interrupted_resolution_build_resumes_to_same_fingerprint(self):
        def stop(event):
            if event["completed_terrains"] == 1:
                raise RuntimeError("simulate interruption")
        with self.assertRaisesRegex(RuntimeError, "simulate interruption"):
            derive_resolution_dataset(self.source, self.output, height_size=16, progress_callback=stop)
        resumed = derive_resolution_dataset(self.source, self.output, height_size=16)
        clean = derive_resolution_dataset(self.source, Path(self.temp.name)/"clean", height_size=16)
        self.assertEqual(resumed["fingerprint"], clean["fingerprint"])

    def test_cannot_claim_detail_by_upsampling_or_repeated_derivation(self):
        with self.assertRaisesRegex(ValueError, "must not upsample"):
            derive_resolution_dataset(self.source, self.output, height_size=64)
        derive_resolution_dataset(self.source, self.output, height_size=24)
        with self.assertRaisesRegex(ValueError, "directly from the native"):
            derive_resolution_dataset(self.output, Path(self.temp.name)/"second", height_size=16)

    def test_progress_is_bounded_and_recipe_qualified_ids_do_not_alias_legacy(self):
        self.assertEqual(len(self.events), 6)
        self.assertEqual(self.events[-1]["completed_samples"], 36)
        self.assertEqual(self.events[-1]["completed_terrains"], 6)
        self.assertTrue(all(r["terrain_id"].startswith("procedural_islands_v2_") for r in load_records(self.source)))

    def test_explicit_split_counts_are_geometry_counts_and_part_of_recipe(self):
        root = Path(self.temp.name)/"split_native"
        options = {**self.kwargs, "terrain_count": 6, "views": 1, "styles": ("natural",)}
        result = generate_dataset(root, **options, split_counts={"train": 1, "val": 4, "test": 1})
        self.assertEqual(result["splits"], {"train": 1, "val": 4, "test": 1})
        with self.assertRaisesRegex(ValueError, "another generation recipe"):
            generate_dataset(root, **options, split_counts={"train": 2, "val": 3, "test": 1})
        with self.assertRaisesRegex(ValueError, "split_counts"):
            generate_dataset(root, **options, split_counts={"train": 1, "val": 1, "test": 1})

    def test_spawn_workers_preserve_sample_order_and_dataset_bytes(self):
        options = {**self.kwargs, "terrain_count": 3, "views": 2, "styles": ("natural", "toon")}
        serial = generate_dataset(Path(self.temp.name)/"serial", **options)
        parallel = generate_dataset(Path(self.temp.name)/"parallel", **options, render_workers=2)
        self.assertEqual(serial["fingerprint"], parallel["fingerprint"])

    def test_source_corruption_is_not_adopted_by_new_variant(self):
        copied = Path(self.temp.name)/"native_copy"
        shutil.copytree(self.source, copied)
        row = load_records(copied)[0]
        (copied/row["rgb_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            derive_resolution_dataset(copied, self.output, height_size=16)


if __name__ == "__main__":
    unittest.main()
