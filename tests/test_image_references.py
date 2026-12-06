"""Real local-image/export integrity, with an explicit fake numerical model.

These tests require no Torch or pretrained weights. They verify manifest and
artifact contracts, not neural-network quality or actual GPU inference.
"""
from __future__ import annotations

import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from heightmap_image.data import preprocess_image, sha256_file
from heightmap_image.references import compare_unet_references, create_reference_manifest, inspect_reference_suite


class ReferenceFixture:
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.folder = self.root / "references"
        self.folder.mkdir()
        self.manifest = self.folder / "manifest.json"
        self.rgb = np.zeros((21, 35, 3), dtype=np.uint8)
        self.rgb[..., 0] = np.arange(35)[None, :] * 6
        self.rgb[..., 1] = np.arange(21)[:, None] * 10
        self.rgb[..., 2] = 72
        Image.fromarray(self.rgb).save(self.folder / "coast.png")
        self.entry = {"id": "coast", "image": "coast.png", "extent_m": 1024.,
                      "category": "stylized", "notes": "Visible coastline; no reference DEM"}

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, entries=None):
        self.manifest.write_text(json.dumps({"schema_version": 1, "references": [self.entry] if entries is None else entries}))


class ReferenceManifestTests(ReferenceFixture, unittest.TestCase):
    def test_auto_manifest_preserves_existing_bytes_and_per_image_extent(self):
        self.write()
        original, stamp = self.manifest.read_bytes(), self.manifest.stat().st_mtime_ns
        report = create_reference_manifest(self.manifest, self.root / "not_used", extent_m=8192., category="ignored")
        self.assertFalse(report["manifest_created"])
        self.assertEqual(report["manifest_source"], "existing")
        self.assertEqual(report["references"][0]["extent_m"], 1024.)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(self.manifest.stat().st_mtime_ns, stamp)

    def test_auto_manifest_empty_or_missing_image_folder_creates_nothing(self):
        folder = self.folder / "images"
        for expected in ("missing_image_directory", "empty_image_directory"):
            with patch("heightmap_image.references._runtime_api", side_effect=AssertionError("No Torch access")):
                report = create_reference_manifest(self.manifest, folder, extent_m=1024.)
            self.assertEqual(report["status"], "no_external_references")
            self.assertEqual(report["reason"], expected)
            self.assertFalse(report["manifest_created"])
            self.assertFalse(self.manifest.exists())
            folder.mkdir(exist_ok=True)
            (folder / "readme.txt").write_text("Not an image")

    def test_auto_manifest_invalid_image_is_not_published_or_left_half_written(self):
        folder = self.folder / "images"
        folder.mkdir()
        Image.fromarray(self.rgb).save(folder / "good.png")
        (folder / "broken.jpg").write_bytes(b"invalid image")
        before = set(self.folder.rglob("*"))
        with self.assertRaises(OSError):
            create_reference_manifest(self.manifest, folder, extent_m=1024.)
        self.assertFalse(self.manifest.exists())
        self.assertEqual(set(self.folder.rglob("*")), before)

    def test_truncated_jpeg_pixel_stream_fails_before_manifest_publication(self):
        folder = self.folder / "images"
        folder.mkdir()
        encoded = io.BytesIO()
        rgb = np.random.default_rng(8).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(encoded, format="JPEG")
        path = folder / "truncated.jpg"
        path.write_bytes(encoded.getvalue()[:-80])
        # Header/container verification alone accepts this file in Pillow.
        with Image.open(path) as image:
            image.verify()
        with self.assertRaises(OSError):
            create_reference_manifest(self.manifest, folder, extent_m=1024.)
        self.assertFalse(self.manifest.exists())
        self.assertFalse(list(self.folder.glob(".reference-manifest-*.tmp")))

    def test_auto_manifest_unicode_names_get_stable_valid_distinct_ids(self):
        folder = self.folder / "images"
        folder.mkdir()
        for name in ("Озеро на острове 1.PNG", "Горное озеро.png", "my coast photo.jpg"):
            Image.fromarray(self.rgb).save(folder / name)
        first = create_reference_manifest(self.manifest, folder, extent_m=900.)
        second_path = self.folder / "another_manifest.json"
        second = create_reference_manifest(second_path, folder, extent_m=900.)
        self.assertTrue(first["manifest_created"])
        self.assertEqual(first["manifest_source"], "created_from_images")
        self.assertEqual(first["reference_count"], 3)
        self.assertEqual(first["suite_fingerprint"], second["suite_fingerprint"])
        identifiers = [reference["id"] for reference in first["references"]]
        self.assertEqual(len(set(identifiers)), 3)
        for reference in first["references"]:
            self.assertRegex(reference["id"], r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
            self.assertEqual(reference["extent_m"], 900.)
            self.assertEqual(reference["category"], "unlabelled")
        self.assertFalse(list(self.folder.glob(".reference-manifest-*.tmp")))

    def test_concurrently_created_manifest_is_not_overwritten(self):
        folder = self.folder / "images"
        folder.mkdir()
        Image.fromarray(self.rgb).save(folder / "auto.png")
        def existing_appears(source, destination):
            self.write([{**self.entry, "extent_m": 2048.}])
            raise FileExistsError("Another process created the manifest")
        with patch("heightmap_image.references.os.link", side_effect=existing_appears):
            report = create_reference_manifest(self.manifest, folder, extent_m=1024.)
        self.assertFalse(report["manifest_created"])
        self.assertEqual(report["references"][0]["extent_m"], 2048.)
        self.assertEqual(report["references"][0]["id"], "coast")
        self.assertFalse(list(self.folder.glob(".reference-manifest-*.tmp")))

    def test_missing_and_empty_suite_are_explicit_skips_before_any_model_access(self):
        for expected in ("missing_manifest", "empty_manifest"):
            with patch("heightmap_image.references._runtime_api", side_effect=AssertionError("No models may load")):
                report = compare_unet_references({}, self.manifest, self.root / "outputs")
            self.assertEqual(report["status"], "no_external_references")
            self.assertEqual(report["reason"], expected)
            self.assertFalse(report["external_reference_inference_completed"])
            self.assertFalse(report["external_domain_quality_measured"])
            self.assertIsNone(report["output_dir"])
            self.assertFalse((self.root / "outputs").exists())
            self.write([])

    def test_manifest_fingerprint_tracks_image_bytes_extent_and_annotations(self):
        self.write()
        original = inspect_reference_suite(self.manifest)
        self.assertEqual(original["reference_count"], 1)
        self.assertEqual(original["references"][0]["source_sha256"], sha256_file(self.folder / "coast.png"))
        same = inspect_reference_suite(self.manifest)
        self.assertEqual(original, same)
        self.entry["extent_m"] = 2048.
        self.write()
        different_extent = inspect_reference_suite(self.manifest)
        self.assertNotEqual(original["suite_fingerprint"], different_extent["suite_fingerprint"])
        self.entry["notes"] = "New fixed review instruction"
        self.write()
        different_notes = inspect_reference_suite(self.manifest)
        self.assertNotEqual(different_extent["suite_fingerprint"], different_notes["suite_fingerprint"])
        Image.fromarray(255 - self.rgb).save(self.folder / "coast.png")
        different_image = inspect_reference_suite(self.manifest)
        self.assertNotEqual(different_notes["suite_fingerprint"], different_image["suite_fingerprint"])

    def test_identifiers_extents_and_unknown_target_fields_are_rejected(self):
        invalid = [
            {"id": "../escape"}, {"id": ""}, {"extent_m": True}, {"extent_m": 0},
            {"extent_m": -1}, {"extent_m": float("nan")}, {"extent_m": float("inf")},
            {"category": ""}, {"heightmap": "not-allowed.npy"},
        ]
        for update in invalid:
            self.write([{**self.entry, **update}])
            with self.subTest(update=update), self.assertRaises(ValueError):
                inspect_reference_suite(self.manifest)
        self.write([self.entry, {**self.entry, "id": "COAST"}])
        with self.assertRaisesRegex(ValueError, "unique"):
            inspect_reference_suite(self.manifest)

    def test_path_escape_absolute_paths_symlinks_and_missing_images_are_rejected(self):
        outside = self.root / "outside.png"
        Image.fromarray(self.rgb).save(outside)
        for path in ("../outside.png", str(outside), "C:/outside.png", "C:\\outside.png", "\\\\server\\outside.png"):
            self.write([{**self.entry, "image": path}])
            with self.subTest(path=path), self.assertRaises(ValueError):
                inspect_reference_suite(self.manifest)
        (self.folder / "link.png").symlink_to(outside)
        self.write([{**self.entry, "image": "link.png"}])
        with self.assertRaises(ValueError):
            inspect_reference_suite(self.manifest)
        self.write([{**self.entry, "image": "missing.png"}])
        with self.assertRaises(FileNotFoundError):
            inspect_reference_suite(self.manifest)

    def test_image_header_bounds_and_corrupt_containers_fail_preflight(self):
        Image.new("RGB", (9000, 8)).save(self.folder / "large.png")
        self.write([{**self.entry, "image": "large.png"}])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            inspect_reference_suite(self.manifest)
        (self.folder / "bad.png").write_bytes(b"not an image")
        self.write([{**self.entry, "image": "bad.png"}])
        with self.assertRaises(OSError):
            inspect_reference_suite(self.manifest)


class ReferenceComparisonTests(ReferenceFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.entry2 = {**self.entry, "id": "coast_wide", "extent_m": 2048., "category": "photo"}
        self.write([self.entry, self.entry2])
        self.checkpoints = {"baseline": self.root / "baseline.pt", "appearance": self.root / "appearance.pt"}
        for name, path in self.checkpoints.items():
            path.write_bytes(name.encode())
        self.loaded, self.sampled = [], []

    def loader(self, path, device, local_dino_repo=None):
        self.loaded.append(Path(path).stem)
        return {"config": {"family": "unet", "data": {"height_size": 32, "image_size": 32}},
                "checkpoint_sha256": sha256_file(path),
                "checkpoint": {"data_fingerprint": "fixture-corpus", "config_fingerprint": "fixture-config"}}

    def sampler(self, session, image, extent_m, **kwargs):
        self.sampled.append((image.copy(), extent_m))
        y, x = np.mgrid[0:32, 0:32]
        # An explicitly fake smooth terrain for exercising the real export path.
        height = (20. * np.sin(x / 8.) + y / 2. + image.mean()).astype(np.float32)
        return height[None]

    def compare(self, **kwargs):
        with patch("heightmap_image.references._runtime_api", return_value=(self.loader, self.sampler)):
            return compare_unet_references(self.checkpoints, self.manifest, self.root / "outputs", device="cpu", **kwargs)

    def test_full_experiment_matrix_is_present_in_each_reference(self):
        self.write([self.entry])
        self.checkpoints = {name: self.root / f"{name}.pt" for name in ("mixed", "styled", "fusion", "water", "joint", "tokens08")}
        for name, path in self.checkpoints.items():
            path.write_bytes(name.encode())
        result = self.compare()
        self.assertEqual(result["model_count"], 6)
        self.assertEqual(set(self.loaded), set(self.checkpoints))
        self.assertEqual(len(self.sampled), 6)

    def test_one_session_per_model_real_exports_and_no_fabricated_quality(self):
        report = self.compare()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(sorted(self.loaded), ["appearance", "baseline"])
        self.assertEqual(len(self.sampled), 4)
        self.assertEqual(report["reference_count"], 2)
        self.assertEqual(report["model_count"], 2)
        self.assertFalse(report["has_ground_truth"])
        self.assertFalse(report["external_domain_quality_measured"])
        self.assertTrue(report["external_reference_inference_completed"])
        self.assertIsNone(report["automatic_winner"])
        self.assertNotIn("rmse_m", json.dumps(report))
        output = Path(report["output_dir"])
        for reference in report["references"]:
            for candidate in reference["candidates"].values():
                self.assertTrue((output / candidate["height_path"]).is_file())
                self.assertEqual((output / candidate["raw_path"]).stat().st_size, 33 * 33 * 2)
                self.assertEqual(candidate["unity"]["terrain_size_x_m"], reference["extent_m"])
        for preview in report["previews"]:
            with Image.open(output / preview["figure_path"]) as image:
                image.verify()
            self.assertLess(*preview["display_height_range_m"])
        review = json.loads((output / "review_template.json").read_text())
        self.assertTrue(all(row["preferred_model"] is None for row in review["references"]))

    def test_identical_request_reuses_verified_outputs_without_loading_models(self):
        first = self.compare()
        receipt = Path(first["output_dir"]) / "reference_comparison.json"
        stamp = receipt.stat().st_mtime_ns
        with patch("heightmap_image.references._runtime_api", side_effect=AssertionError("cache must avoid models")):
            cached = compare_unet_references(self.checkpoints, self.manifest, self.root / "outputs")
        self.assertEqual(first, cached)
        self.assertEqual(stamp, receipt.stat().st_mtime_ns)

    def test_changed_source_or_checkpoint_gets_a_separate_comparison(self):
        original = self.compare()
        original_receipt = Path(original["output_dir"]) / "reference_comparison.json"
        before = original_receipt.read_bytes()
        Image.fromarray(255 - self.rgb).save(self.folder / "coast.png")
        changed_image = self.compare()
        self.assertNotEqual(original["comparison_id"], changed_image["comparison_id"])
        self.checkpoints["appearance"].write_bytes(b"different-checkpoint")
        changed_model = self.compare()
        self.assertNotEqual(changed_image["comparison_id"], changed_model["comparison_id"])
        self.assertEqual(original_receipt.read_bytes(), before)

    def test_corrupted_cached_numeric_artifact_is_rejected(self):
        report = self.compare()
        relative = report["references"][0]["candidates"]["baseline"]["height_path"]
        path = Path(report["output_dir"]) / relative
        height = np.load(path, allow_pickle=False)
        np.save(path, height + 1., allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.compare()

    def test_cached_preview_path_identity_and_shared_height_range_cannot_be_changed(self):
        report = self.compare()
        receipt = Path(report["output_dir"]) / "reference_comparison.json"
        original = receipt.read_text()
        for field, replacement in (("figure_path", "../../outside.png"),
                                   ("reference_id", "different_reference"),
                                   ("display_height_range_m", [-10000., 10000.])):
            altered = json.loads(original)
            altered["previews"][0][field] = replacement
            receipt.write_text(json.dumps(altered))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "preview"):
                self.compare()

    def test_exif_alpha_preprocessing_is_shared_with_ordinary_inference(self):
        rgba = np.zeros((20, 30, 4), dtype=np.uint8)
        rgba[..., :3] = (180, 40, 20)
        rgba[:, :15, 3] = 255
        original = Image.fromarray(rgba)
        exif = original.getexif()
        exif[274] = 6
        original.save(self.folder / "oriented.png", exif=exif)
        self.write([{**self.entry, "image": "oriented.png"}])
        self.compare()
        with Image.open(self.folder / "oriented.png") as source:
            expected = preprocess_image(source, 32)
        for actual, _ in self.sampled:
            np.testing.assert_array_equal(actual, expected)

    def test_non_unet_checkpoint_and_invalid_model_names_are_rejected(self):
        self.checkpoints = {"../escape": self.root / "baseline.pt"}
        with self.assertRaises(ValueError):
            self.compare()
        self.checkpoints = {"baseline": self.root / "baseline.pt"}
        def wrong_loader(*args, **kwargs):
            result = self.loader(*args, **kwargs)
            result["config"]["family"] = "ddpm"
            return result
        with patch("heightmap_image.references._runtime_api", return_value=(wrong_loader, self.sampler)):
            with self.assertRaisesRegex(ValueError, "restricted to UNet"):
                compare_unet_references(self.checkpoints, self.manifest, self.root / "outputs")


if __name__ == "__main__":
    unittest.main()
