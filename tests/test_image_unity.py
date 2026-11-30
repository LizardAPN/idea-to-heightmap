"""Contract tests run without Unity/Torch; a real Editor render is separate.

The stub process test validates job serialization, binary buffer orientation,
label import, normalization, cache verification and failure atomicity. It does
NOT prove that Unity C# compiles or that graphics shaders render correctly.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from heightmap_image.geometry import make_camera, project_points, grid_world
from heightmap_image.moge import build_geometry_condition
from heightmap_image.unity import (
    _camera_job, _prepare_job, _read_exact, _resize_render_cameras, _safe_path, _visible_nodes, build_command, editor_visible_path,
    detect_unity_editor, native_terrain_resolution, render_dataset,
)


class UnityContractTests(unittest.TestCase):
    def test_native_resolution_preserves_endpoint_contract(self):
        self.assertEqual(native_terrain_resolution(32), 33)
        self.assertEqual(native_terrain_resolution(64), 65)
        self.assertEqual(native_terrain_resolution(256), 257)
        self.assertEqual(native_terrain_resolution(257), 257)
        self.assertEqual(native_terrain_resolution(4097), 4097)
        with self.assertRaises(ValueError):
            native_terrain_resolution(4098)

    def test_capture_command_keeps_graphics_and_quotes_as_arguments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command = build_command(root / "Unity", root / "Project with spaces", root / "job.json",
                                    root / "result.json", root / "Editor.log")
            self.assertNotIn("-nographics", command)
            self.assertEqual(command[command.index("-projectPath") + 1], str(root / "Project with spaces"))
            self.assertEqual(command[command.index("-executeMethod") + 1], "HeightmapDataset.TerrainDatasetCapture.Run")

    def test_missing_explicit_editor_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                detect_unity_editor(Path(temporary) / "Unity")

    def test_wsl_paths_are_converted_before_passing_to_windows_editor(self):
        native = "C:\\Users\\tester\\AppData\\Local\\Temp\\Project with spaces"
        with mock.patch("heightmap_image.unity._windows_editor_on_wsl", return_value=True), \
             mock.patch("heightmap_image.unity.shutil.which", return_value="/usr/bin/wslpath"), \
             mock.patch("heightmap_image.unity.subprocess.run",
                        return_value=subprocess.CompletedProcess([], 0, stdout=native + "\n")) as runner:
            converted = editor_visible_path("/mnt/c/Users/tester/AppData/Local/Temp/Project with spaces", "/mnt/c/Unity.exe")
        self.assertEqual(converted, native)
        self.assertEqual(runner.call_args.args[0][:2], ["/usr/bin/wslpath", "-w"])
        self.assertEqual(len(runner.call_args.args[0]), 3)

    def test_paths_and_camera_handedness_are_validated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for value in ("../outside.npz", "/etc/passwd", "C:\\private\\file.npz"):
                with self.assertRaises(ValueError):
                    _safe_path(root, value)
        camera = make_camera(1024, 32)
        flat = _camera_job(camera)
        self.assertEqual(len(flat["K"]), 9)
        camera["camera_to_world"][0][0] *= -1
        with self.assertRaises(ValueError):
            _camera_job(camera)

    def test_truncated_editor_buffer_is_not_a_valid_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.f32"
            path.write_bytes(b"\0" * 15)
            with self.assertRaises(ValueError):
                _read_exact(path, "<f4", (2, 2))

    def test_render_resize_preserves_world_ray_and_original_metadata(self):
        camera = make_camera(100, 32)
        row = {"camera": camera}
        changed = _resize_render_cameras([row], 448)[0]
        old_k, new_k = np.asarray(camera["K"]), np.asarray(changed["camera"]["K"])
        self.assertEqual(camera["width"], 32)
        self.assertEqual(changed["camera"]["width"], 448)
        self.assertEqual(changed["source_camera"], camera)
        original_pixel = np.array([9., 24., 1.])
        resized_pixel = np.array([(9.+.5)*14-.5, (24.+.5)*14-.5, 1.])
        np.testing.assert_allclose(np.linalg.solve(old_k, original_pixel), np.linalg.solve(new_k, resized_pixel))
        with self.assertRaises(ValueError):
            _resize_render_cameras([row], True)

    def test_style_partners_keep_tree_positions_and_independent_appearance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(root / "height.npz", height_m=np.ones((32, 32), dtype=np.float32),
                     valid_mask=np.ones((32, 32), dtype=bool))
            common = {"terrain_id": "terrain", "view_id": "view0", "height_path": "height.npz",
                      "extent_m": 100., "camera": make_camera(100, 32)}
            rows = [{**common, "sample_id": "terrain_natural", "style_id": "natural"},
                    {**common, "sample_id": "terrain_toon", "style_id": "toon"}]
            work = root / "work"; work.mkdir()
            job = _prepare_job(root, rows, work, root / "Unity", True, 50)
            first, second = job["samples"]
            self.assertEqual(first["geometry_seed"], second["geometry_seed"])
            self.assertNotEqual(first["seed"], second["seed"])

    def test_visibility_never_marks_water_or_trees_as_bare_ground(self):
        camera = make_camera(100, 64, elevation_deg=50)
        h = np.zeros((16, 16), dtype=np.float32)
        uv, z = project_points(grid_world(h, 100), camera)
        depth = np.full((64, 64), np.nan, dtype=np.float32)
        ground = np.zeros((64, 64), dtype=bool)
        u = np.rint(uv[..., 0]).astype(int)
        v = np.rint(uv[..., 1]).astype(int)
        inside = (u >= 0) & (u < 64) & (v >= 0) & (v < 64)
        depth[v[inside], u[inside]] = z[inside]
        ground[v[inside], u[inside]] = True
        visible = _visible_nodes(h, 100, camera, depth, ground)
        self.assertGreater(int(visible.sum()), 100)
        self.assertFalse(_visible_nodes(h, 100, camera, depth, np.zeros_like(ground)).any())
        self.assertFalse(_visible_nodes(h, 100, camera, depth * .5, ground).any())


class GeometryConditionTests(unittest.TestCase):
    def test_explicit_pose_converts_camera_points_to_metric_height(self):
        camera = make_camera(100, 8)
        pose = np.asarray(camera["camera_to_world"])
        world = np.array([[[-25., 10., 25.], [25., 20., -25.]]])
        local = (world - pose[:3, 3]) @ pose[:3, :3]
        prediction = {"points": local, "mask": np.ones((1, 2), dtype=bool)}
        result = build_geometry_condition(prediction, camera_to_world=pose, extent_m=100, height_size=5,
                                          normalization={"mean_m": 10., "std_m": 5.},
                                          pixel_ground_mask=np.ones((1, 2), dtype=bool))
        self.assertEqual(result.shape, (2, 5, 5))
        self.assertEqual(result[1].sum(), 2)
        self.assertAlmostEqual(float(result[0, 1, 1]), 0.)
        self.assertAlmostEqual(float(result[0, 3, 3]), 2.)
        self.assertTrue((result[0][result[1] == 0] == 0).all())

    def test_semantic_mask_and_bad_alignment_are_not_ignored(self):
        camera = make_camera(100, 8)
        pose = np.asarray(camera["camera_to_world"])
        local = (np.array([[[0., 10., 0.]]]) - pose[:3, 3]) @ pose[:3, :3]
        result = build_geometry_condition({"points": local, "mask": np.ones((1, 1), dtype=bool)},
                                          camera_to_world=pose, extent_m=100, height_size=5,
                                          normalization={"mean_m": 0., "std_m": 1.},
                                          pixel_ground_mask=np.zeros((1, 1), dtype=bool))
        self.assertFalse(result.any())
        with self.assertRaises(ValueError):
            build_geometry_condition({"points": local, "mask": np.ones((1, 1), dtype=bool)},
                                     camera_to_world=np.eye(4), extent_m=100, height_size=5,
                                     normalization={"mean_m": 0., "std_m": 1.},
                                     pixel_ground_mask=np.ones((1, 1), dtype=bool))


class UnityImportIntegrationTests(unittest.TestCase):
    @staticmethod
    def simulated_editor(command, **kwargs):
        from heightmap_image.rendering import render_heightfield
        job_path = Path(command[command.index("-heightmapJob") + 1])
        result_path = Path(command[command.index("-heightmapResult") + 1])
        log_path = Path(command[command.index("-logFile") + 1])
        job = json.loads(job_path.read_text())
        for sample in job["samples"]:
            n = sample["height_size"]
            # Simulate a renderer's changed sampled surface. Import MUST update
            # targets and train normalization instead of retaining source labels.
            height = np.fromfile(sample["height_file"], dtype="<f4").reshape(n, n) + np.float32(7.)
            camera = {"K": np.asarray(sample["K"]).reshape(3, 3).tolist(),
                      "camera_to_world": np.asarray(sample["camera_to_world"]).reshape(4, 4).tolist(),
                      "width": sample["width"], "height": sample["height"],
                      "near_m": sample["near_m"], "far_m": sample["far_m"], "projection": "perspective"}
            captured = render_heightfield(height, sample["extent_m"], camera, style=sample["style"],
                                          seed=sample["seed"],
                                          water_level_m=sample["water_level_m"] if sample["has_water"] else None)
            prefix = Path(job["output_dir"]) / sample["sample_id"]
            np.asarray(captured["rgb"], dtype="u1").tofile(str(prefix) + ".rgb.u8")
            height.astype("<f4").tofile(str(prefix) + ".target.f32")
            classes = captured["image_ground_mask"].astype(np.float32) + captured["image_water_mask"] * 2
            scene = np.stack([np.nan_to_num(captured["scene_depth"]), classes], axis=-1)
            terrain = np.stack([np.nan_to_num(captured["terrain_depth"]), np.isfinite(captured["terrain_depth"])], axis=-1)
            scene.astype("<f4").tofile(str(prefix) + ".scene.f32")
            terrain.astype("<f4").tofile(str(prefix) + ".terrain.f32")
        result_path.write_text(json.dumps({"success": True, "sample_count": len(job["samples"]),
                                           "unity_version": "TEST_STUB_NOT_AN_EDITOR", "schema_version": 1}))
        log_path.write_text("Test stub exercised Python import only. No Unity engine ran.\n")
        return subprocess.CompletedProcess(command, 0, stderr="")

    def test_complete_binary_import_is_auditable_and_reusable(self):
        from heightmap_image.data import audit_dataset
        from heightmap_image.synthetic import generate_dataset
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "unity"
            generate_dataset(source, terrain_count=6, height_size=32, image_size=32, views=1, styles=("natural",))
            editor = root / "Unity"
            editor.write_text("test placeholder")
            with mock.patch("heightmap_image.unity.subprocess.run", side_effect=self.simulated_editor):
                result = render_dataset(source, output, editor_path=editor, image_size=48)
            self.assertFalse(result["cached"])
            self.assertTrue(audit_dataset(output)["passed"])
            original_norm = json.loads((source / "normalization.json").read_text())
            rendered_norm = json.loads((output / "normalization.json").read_text())
            self.assertAlmostEqual(rendered_norm["mean_m"] - original_norm["mean_m"], 7., places=5)
            provenance = json.loads((output / "dataset.json").read_text())
            self.assertAlmostEqual(provenance["unity_resampling_max_error_m"], 7., places=4)
            self.assertEqual(provenance["unity_request"]["image_size"], 48)
            manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(manifest[0]["camera"]["width"], 48)
            self.assertEqual(manifest[0]["source_camera"]["width"], 32)
            with Image.open(output / manifest[0]["rgb_path"]) as image:
                self.assertEqual(image.size, (48, 48))
            with mock.patch("heightmap_image.unity.subprocess.run", side_effect=AssertionError("must reuse")):
                self.assertTrue(render_dataset(source, output, editor_path=editor, image_size=48)["cached"])
            with self.assertRaises(FileExistsError):
                render_dataset(source, output, editor_path=editor, trees=True)

    def test_failed_editor_never_publishes_partial_dataset(self):
        from heightmap_image.synthetic import generate_dataset
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "unity"
            generate_dataset(source, terrain_count=6, height_size=32, image_size=32, views=1, styles=("natural",))
            editor = root / "Unity"
            editor.write_text("test placeholder")
            with mock.patch("heightmap_image.unity.subprocess.run",
                            return_value=subprocess.CompletedProcess([], 1, stderr="compile failed")):
                with self.assertRaises(RuntimeError):
                    render_dataset(source, output, editor_path=editor)
            self.assertFalse(output.exists())
            self.assertTrue((source / "dataset.json").is_file())


if __name__ == "__main__":
    unittest.main()
