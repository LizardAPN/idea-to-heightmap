"""Numerical, split-integrity and restart tests; no PyTorch/Unity downloads."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from heightmap_image.data import (ImageTerrainDataset, audit_dataset, load_numpy_sample,
                                 load_records, preprocess_image, sha256_file)
from heightmap_image.geometry import (make_camera, partial_heightmap, pixel_rays,
                                     project_points, sample_height, unproject_depth)
from heightmap_image.rendering import render_heightfield
from heightmap_image.synthetic import FAMILIES, generate_dataset, procedural_heightmap


class GeometryTests(unittest.TestCase):
    def test_pinhole_roundtrip_uses_optical_z(self):
        camera = make_camera(400., (25, 33), elevation_deg=41., target_height_m=30.)
        depth = np.full((25, 33), 300., dtype=np.float32)
        points = unproject_depth(depth, camera)
        uv, recovered = project_points(points, camera)
        v, u = np.indices(depth.shape)
        np.testing.assert_allclose(uv[..., 0], u, atol=1e-10)
        np.testing.assert_allclose(uv[..., 1], v, atol=1e-10)
        np.testing.assert_allclose(recovered, depth, atol=1e-10)
        self.assertGreater(np.linalg.norm(points[0, 0]-np.asarray(camera["camera_to_world"])[:3, 3]), 300)

    def test_flat_surface_depth_matches_analytic_plane(self):
        h = np.full((16, 16), 25., dtype=np.float32)
        camera = make_camera(200, 48, target_height_m=25.)
        rendered = render_heightfield(h, 200, camera)
        origin, rays = pixel_rays(camera)
        analytic = (25-origin[1])/rays[..., 1]
        visible = rendered["image_ground_mask"]
        self.assertGreater(visible.sum(), 50)
        np.testing.assert_allclose(rendered["terrain_depth"][visible], analytic[visible], atol=1e-4)
        self.assertGreater(rendered["visible_mask"].mean(), .8)
        partial, valid = partial_heightmap(rendered["terrain_depth"], camera, 200, 16)
        self.assertGreater(valid.sum(), 50)
        np.testing.assert_allclose(partial[valid], 25., atol=5e-5)

    def test_water_occludes_bottom_without_destroying_ground_depth(self):
        h = np.full((16, 16), -10., dtype=np.float32)
        camera = make_camera(200, 40)
        rendered = render_heightfield(h, 200, camera, water_level_m=0.)
        self.assertTrue(rendered["water_mask"].all())
        self.assertFalse(rendered["visible_mask"].any())
        self.assertFalse(rendered["image_ground_mask"].any())
        hit = np.isfinite(rendered["terrain_depth"])
        self.assertTrue(np.all(rendered["scene_depth"][hit] < rendered["terrain_depth"][hit]))

    def test_style_changes_only_appearance(self):
        h = procedural_heightmap(24, seed=12)
        camera = make_camera(1024, 48)
        a = render_heightfield(h, 1024, camera, style="natural", seed=1, water_level_m=0.)
        b = render_heightfield(h, 1024, camera, style="clay", seed=2, water_level_m=0.)
        np.testing.assert_array_equal(a["terrain_depth"], b["terrain_depth"])
        np.testing.assert_array_equal(a["visible_mask"], b["visible_mask"])
        self.assertGreater(np.abs(a["rgb"].astype(float)-b["rgb"]).mean(), 2)

    def test_height_sampling_row_zero_is_north(self):
        h = np.array([[10, 20], [30, 40]], dtype=float)
        actual = sample_height(h, np.array([-50., 50., 0.]), np.array([50., -50., 0.]), 100.)
        np.testing.assert_allclose(actual, [10, 40, 25])

    def test_rendered_depth_lies_on_height_surface_not_vertical_tile_walls(self):
        x, z = np.meshgrid(np.linspace(-1, 1, 24), np.linspace(1, -1, 24))
        h = (80+60*np.cos(2*x)+55*np.sin(3*z)).astype(np.float32)
        camera = make_camera(200, 48, elevation_deg=18, target_height_m=50)
        rendered = render_heightfield(h, 200, camera)
        points = unproject_depth(rendered["terrain_depth"], camera)
        valid = np.isfinite(points).all(axis=-1)
        self.assertGreater(valid.sum(), 20)
        p = points[valid]
        surface = sample_height(h, p[:, 0], p[:, 2], 200)
        np.testing.assert_allclose(p[:, 1], surface, atol=1e-3)


class ImageDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/"pairs"
        self.kwargs = dict(terrain_count=3, height_size=16, image_size=32, views=4,
                           styles=("natural", "clay"), seed=19, extent_m=300.)
        self.report = generate_dataset(self.root, **self.kwargs)

    def tearDown(self):
        self.temp.cleanup()

    def _update_receipt(self):
        path = self.root/"dataset.json"
        receipt = json.loads(path.read_text())
        receipt["manifest_sha256"] = sha256_file(self.root/"manifest.jsonl")
        receipt["normalization_sha256"] = sha256_file(self.root/"normalization.json")
        path.write_text(json.dumps(receipt))

    def _write_rows(self, rows):
        (self.root/"manifest.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        self._update_receipt()

    def test_all_views_and_styles_stay_in_one_geometry_split(self):
        rows = load_records(self.root)
        self.assertEqual(len(rows), 24)
        for terrain in {r["terrain_id"] for r in rows}:
            selected = [r for r in rows if r["terrain_id"] == terrain]
            self.assertEqual(len({r["split"] for r in selected}), 1)
            self.assertEqual(len(selected), 8)
        self.assertEqual(set(self.report["splits"]), {"train", "val", "test"})

    def test_normalization_counts_unique_training_geometries(self):
        rows = load_records(self.root, "train")
        norm = json.loads((self.root/"normalization.json").read_text())
        self.assertEqual(norm["pixel_count"], 16*16)
        sample = load_numpy_sample(self.root, rows[0])
        np.testing.assert_allclose(norm["mean_m"], sample["height_m"].mean(), rtol=1e-6)
        self.assertAlmostEqual(float(sample["height"].mean()), 0., places=6)
        self.assertAlmostEqual(float(sample["height"].std()), 1., places=6)

    def test_rotation_targets_and_style_partners(self):
        rows = load_records(self.root, "train")
        targets = {}
        for row in rows:
            targets[row["view_id"]] = load_numpy_sample(self.root, row)["height_m"][0]
        for k in range(4):
            np.testing.assert_array_equal(targets[k], np.rot90(targets[0], k))
        data = ImageTerrainDataset(self.root, image_size=48)
        a = data.rows[0]
        b = data.rows[data.style_partner(0)]
        self.assertEqual((a["terrain_id"], a["view_id"]), (b["terrain_id"], b["view_id"]))
        self.assertNotEqual(a["style_id"], b["style_id"])
        self.assertEqual(data.numpy_sample(0)["image"].shape, (3, 48, 48))

    def test_preprocessing_is_shared_and_preserves_aspect(self):
        rgb = np.full((20, 40, 3), 200, dtype=np.uint8)
        actual = preprocess_image(rgb, 40)
        self.assertEqual(actual.shape, (3, 40, 40))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue((actual[:, :10] == 0).all())
        self.assertTrue((actual[:, 10:30] > 0).all())
        np.testing.assert_array_equal(actual, preprocess_image(Image.fromarray(rgb), 40))
        row = load_records(self.root)[0]
        sample = load_numpy_sample(self.root, row, image_size=48)
        np.testing.assert_array_equal(sample["image"], preprocess_image(sample["rgb"], 48))

    def test_cache_reuse_does_not_rewrite_and_checks_corruption(self):
        before = (self.root/"manifest.jsonl").stat().st_mtime_ns
        self.assertTrue(generate_dataset(self.root, **self.kwargs)["reused"])
        self.assertEqual(before, (self.root/"manifest.jsonl").stat().st_mtime_ns)
        row = load_records(self.root)[0]
        (self.root/row["rgb_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            generate_dataset(self.root, **self.kwargs)

    def test_changed_recipe_requires_new_directory(self):
        with self.assertRaisesRegex(ValueError, "another generation recipe"):
            generate_dataset(self.root, **{**self.kwargs, "seed": 20})

    def test_cross_split_source_group_rejected_even_with_updated_receipt(self):
        rows = load_records(self.root)
        train_group = next(r["group_id"] for r in rows if r["split"] == "train")
        for row in rows:
            if row["split"] == "val":
                row["group_id"] = train_group
        self._write_rows(rows)
        with self.assertRaisesRegex(ValueError, "crosses"):
            audit_dataset(self.root)

    def test_normalization_cannot_be_replaced_with_validation_statistics(self):
        path = self.root/"normalization.json"
        norm = json.loads(path.read_text())
        norm["mean_m"] += 30
        path.write_text(json.dumps(norm))
        self._update_receipt()
        with self.assertRaisesRegex(ValueError, "Normalization does not match"):
            audit_dataset(self.root)

    def test_resume_rebuilds_missing_uncommitted_view(self):
        records = load_records(self.root)
        last = records[-1]
        receipt_path = self.root/"dataset.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["status"] = "building"
        receipt_path.write_text(json.dumps(receipt))
        progress = self.root/"progress.jsonl"
        progress.write_text("".join(json.dumps(row)+"\n" for row in records[:-1])+"{partial")
        (self.root/last["rgb_path"]).unlink()
        (self.root/last["aux_path"]).unlink()
        result = generate_dataset(self.root, **self.kwargs)
        self.assertTrue(result["passed"])
        self.assertFalse(result["reused"])
        self.assertEqual(len(load_records(self.root)), 24)
        self.assertEqual(load_records(self.root)[-1]["rgb_sha256"], last["rgb_sha256"])


class ProceduralTests(unittest.TestCase):
    def test_families_are_repeatable_and_distinct(self):
        arrays = []
        for family in FAMILIES:
            h = procedural_heightmap(32, seed=123, family=family)
            self.assertEqual(h.dtype, np.float32)
            self.assertTrue(np.isfinite(h).all())
            self.assertLess(h.min(), 0)
            self.assertGreater(h.max(), 20)
            np.testing.assert_array_equal(h, procedural_heightmap(32, seed=123, family=family))
            arrays.append(h)
        self.assertEqual(len({a.tobytes() for a in arrays}), len(FAMILIES))

    def test_prepared_dem_keeps_regions_and_declares_metric_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root/"processed"
            processed.mkdir()
            rows = []
            for index, split in enumerate(("train", "val", "test")):
                rng = np.random.default_rng(10+index)
                h = (100*index+rng.normal(size=(1, 8, 8))*8).astype(np.float32)
                filename = f"{split}.npz"
                np.savez_compressed(processed/filename, height_m=h, valid_mask=np.ones_like(h, dtype=bool),
                                    land_proxy=np.ones_like(h, dtype=bool), slope_deg=np.zeros_like(h),
                                    metadata=np.array(json.dumps({})))
                rows.append({"patch_id": split, "path": filename, "source_id": f"region_{index}",
                             "region": f"region_{index}", "split": split, "row": 0, "col": 0,
                             "height": 8, "width": 8, "resolution_m": 10., "sha256": sha256_file(processed/filename),
                             "source_bounds_wgs84": [index*10, 0, index*10+1, 1]})
            (processed/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            target = root/"images"
            report = generate_dataset(target, terrain_count=0, height_size=16, image_size=32, views=1,
                                      styles=("clay",), processed_dir=processed, extent_m=140.)
            self.assertTrue(report["passed"])
            generated = load_records(target)
            self.assertEqual({row["split"] for row in generated}, {"train", "val", "test"})
            for row in generated:
                self.assertEqual(row["source"]["uniform_scale"], 2.)
                self.assertIsNone(row["water_level_m"])
                self.assertEqual(row["source"]["kind"], "prepared_dem")


if __name__ == "__main__":
    unittest.main()
