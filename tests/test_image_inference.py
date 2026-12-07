"""Actual Torch inference/export integrity tests; no downloads or installations."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageOps

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True
    from heightmap_image import CHECKPOINT_SCHEMA
    from heightmap_image.config import config_fingerprint, experiment_config
    from heightmap_image.data import preprocess_image
    from heightmap_image.inference import generate_from_image, load_inference, sample_heightmaps
    from heightmap_image.models import build_system
    from heightmap_ml.system import save_checkpoint


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: numerical image sampling/export checks not executed")
class ImageInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.checkpoints = {}
        for family in ("unet", "ddpm", "ldm", "dit"):
            torch.manual_seed(123)
            config = experiment_config(family, "smoke", dataset_dir="unused", output_dir="unused")
            system = build_system(config)
            if system.vae is not None:
                system.vae.requires_grad_(False)
            state = {
                "schema": CHECKPOINT_SCHEMA, "phase": "train", "config": config,
                "config_fingerprint": config_fingerprint(config), "data_fingerprint": "fixture",
                "normalization": {"mean_m": 3., "std_m": 2.}, "latent_scale": 1.25,
                "model": system.state_dict(),
                "ema": {name: parameter.detach().clone() for name, parameter in system.named_parameters()
                        if parameter.requires_grad},
            }
            destination = cls.root/f"{family}.pt"
            save_checkpoint(destination, state)
            cls.checkpoints[family] = destination
        rgb = np.zeros((20, 36, 3), dtype=np.uint8)
        rgb[:, :18, 0] = 255
        rgb[:, 18:, 2] = 255
        cls.reference = cls.root/"reference.png"
        Image.fromarray(rgb).save(cls.reference)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        cls.temporary.cleanup()

    def test_all_families_load_complete_checkpoints_and_sample_numeric_heights(self):
        image = preprocess_image(np.full((24, 40, 3), 160, dtype=np.uint8), 64)
        for family, path in self.checkpoints.items():
            with self.subTest(family=family):
                session = load_inference(path, "cpu")
                first = sample_heightmaps(session, image, 128., seed=24)
                again = sample_heightmaps(session, image, 128., seed=24)
                self.assertEqual(first.shape, (1, 32, 32))
                self.assertEqual(first.dtype, np.float32)
                self.assertTrue(np.isfinite(first).all())
                np.testing.assert_array_equal(first, again)
                if family == "unet":
                    np.testing.assert_array_equal(first, sample_heightmaps(session, image, 128., seed=25))
                elif family == "ddpm":
                    self.assertFalse(np.array_equal(first, sample_heightmaps(session, image, 128., seed=25)))

    def test_studio_loads_checkpoint_and_predicts_the_same_height_as_offline_sampling(self):
        from heightmap_image.terrain_studio import load_studio
        path = self.checkpoints["unet"]
        status, predict = load_studio(self.root, path, device="cpu")
        with Image.open(self.reference) as im:
            image = preprocess_image(im, status["image_size"])
        session = load_inference(path, "cpu")
        expected = sample_heightmaps(session, image, 1024.)[0]
        np.testing.assert_array_equal(predict(image, 1024.), expected)
        self.assertEqual(status["checkpoint_sha256"], session["checkpoint_sha256"])

    def test_load_rejects_nonfinite_mean_and_incomplete_ema(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = torch.load(self.checkpoints["unet"], map_location="cpu", weights_only=True)
            source["normalization"]["mean_m"] = float("nan")
            path = Path(temporary)/"invalid_mean.pt"
            save_checkpoint(path, source)
            with self.assertRaises(ValueError):
                load_inference(path, "cpu")
            source = torch.load(self.checkpoints["unet"], map_location="cpu", weights_only=True)
            source["ema"].pop(next(iter(source["ema"])))
            path = Path(temporary)/"missing_ema.pt"
            save_checkpoint(path, source)
            with self.assertRaises(ValueError):
                load_inference(path, "cpu")

    def test_geometry_is_not_silently_fed_to_an_rgb_only_trained_checkpoint(self):
        session = load_inference(self.checkpoints["unet"], "cpu")
        with self.assertRaises(ValueError):
            sample_heightmaps(session, np.ones((3, 64, 64), dtype=np.float32), 128.,
                              geometry=np.zeros((2, 32, 32), dtype=np.float32))

    def test_export_receipt_records_resolved_sampling_and_reuses_identical_request(self):
        import matplotlib
        before_backend = matplotlib.get_backend()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"generation"
            receipt = generate_from_image(self.checkpoints["unet"], self.reference, output,
                                          extent_m=128., seeds=(4,), device="cpu")
            self.assertEqual(receipt["request"]["sampling_steps"], 1)
            self.assertEqual(receipt["request"]["guidance_scale"], 1.)
            self.assertEqual(receipt["request"]["unity_resolution"], 33)
            self.assertFalse(receipt["seed_controls_output"])
            self.assertFalse(receipt["has_ground_truth"])
            self.assertIn("model_input.png", receipt["files"])
            stamp = (output/"generation.json").stat().st_mtime_ns
            reused = generate_from_image(self.checkpoints["unet"], self.reference, output,
                                         extent_m=128., seeds=(4,), device="cpu", sampling_steps=1,
                                         guidance_scale=1., unity_resolution=33)
            self.assertEqual(reused, receipt)
            self.assertEqual((output/"generation.json").stat().st_mtime_ns, stamp)
            metadata = receipt["variants"][0]["metadata"]
            self.assertAlmostEqual(metadata["terrain_size_x_m"], 128.)
            self.assertAlmostEqual(metadata["source_resolution_m"], 128/31)
            self.assertEqual((output/"seed_4/heightmap.raw").stat().st_size, 33*33*2)
            self.assertEqual(matplotlib.get_backend(), before_backend)

    def test_external_exif_orientation_and_alpha_match_the_shared_preprocessor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rgb = np.zeros((16, 32, 3), dtype=np.uint8)
            rgb[:, :16, 0] = 255
            rgb[:, 16:, 1] = 255
            source = Image.fromarray(rgb)
            exif = source.getexif()
            exif[274] = 6  # Rotate 90 degrees clockwise for display.
            source.save(root/"rotated.jpg", exif=exif)
            generate_from_image(self.checkpoints["unet"], root/"rotated.jpg", root/"rotated",
                                extent_m=128., seeds=(1,), device="cpu")
            with Image.open(root/"rotated.jpg") as original:
                expected_input = preprocess_image(original, 64)
                expected_reference = np.asarray(ImageOps.exif_transpose(original).convert("RGB"))
            with Image.open(root/"rotated/model_input.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), np.rint(expected_input.transpose(1, 2, 0)*255).astype(np.uint8))
            with Image.open(root/"rotated/reference.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), expected_reference)
            rgba = np.full((16, 24, 4), 255, dtype=np.uint8)
            rgba[:, :12, 3] = 0
            Image.fromarray(rgba).save(root/"alpha.png")
            generate_from_image(self.checkpoints["unet"], root/"alpha.png", root/"alpha",
                                extent_m=128., seeds=(2,), device="cpu")
            with Image.open(root/"alpha/reference.png") as saved:
                self.assertEqual(int(np.asarray(saved)[:, :12].max()), 0)

    def test_cached_finite_height_change_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"generation"
            generate_from_image(self.checkpoints["unet"], self.reference, output,
                                extent_m=128., seeds=(4,), device="cpu")
            height_path = output/"seed_4/height_m.npy"
            height = np.load(height_path, allow_pickle=False)
            height[10, 10] += 1.
            np.save(height_path, height, allow_pickle=False)
            with self.assertRaises(ValueError):
                generate_from_image(self.checkpoints["unet"], self.reference, output,
                                    extent_m=128., seeds=(4,), device="cpu")

    def test_cached_receipt_cannot_omit_artifacts_or_change_the_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"generation"
            receipt = generate_from_image(self.checkpoints["unet"], self.reference, output,
                                          extent_m=128., seeds=(4,), device="cpu")
            receipt["files"].pop("seed_4/height_m.npy")
            (output/"generation.json").write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_from_image(self.checkpoints["unet"], self.reference, output,
                                    extent_m=128., seeds=(4,), device="cpu")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"generation"
            receipt = generate_from_image(self.checkpoints["unet"], self.reference, output,
                                          extent_m=128., seeds=(4,), device="cpu")
            receipt["request"]["extent_m"] = 256.
            (output/"generation.json").write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                generate_from_image(self.checkpoints["unet"], self.reference, output,
                                    extent_m=128., seeds=(4,), device="cpu")


if __name__ == "__main__":
    unittest.main()
