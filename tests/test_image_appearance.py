"""Appearance-policy contracts, real paired data, and checkpoint compatibility.

All tests except the tensor-adapter check run with NumPy/Pillow only. The
fixtures use the actual procedural dataset, not mocked sample dictionaries.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from heightmap_image.appearance import augment_appearance
from heightmap_image.config import apply_overrides, config_fingerprint, experiment_config, validate_config
from heightmap_image.data import ImageTerrainDataset
from heightmap_image.synthetic import generate_dataset


def gradient_rgb():
    height, width = 18, 20
    v, u = np.indices((height, width))
    return np.stack((u / (width - 1), v / (height - 1), (u + v) / (height + width - 2))).astype(np.float32)


class AppearancePolicyTests(unittest.TestCase):
    def test_legacy_rgb_matches_prechange_byte_snapshots(self):
        # Recorded before introducing appearance.py; safeguards resumable runs
        # against changes in the old dataset's RNG namespace or PIL ordering.
        expected = {
            0: "2e3ea4320e67a5565bf224a087dfb4fe2e5b17addf8d3ba83af9accb13099a76",
            3: "10345acd1860f062cc28f3ac1936aa445597b8af181105c648f65588c67101f4",
        }
        for epoch, digest in expected.items():
            actual = augment_appearance(gradient_rgb(), seed=42, epoch=epoch,
                                        sample_id="sample_one", policy="legacy")
            self.assertEqual(hashlib.sha256(actual.tobytes()).hexdigest(), digest)

    def test_streams_are_repeatable_and_separate_epoch_and_role(self):
        rgb = gradient_rgb()
        first = {}
        for epoch in range(12):
            for role in ("primary", "paired"):
                first[epoch, role] = augment_appearance(rgb, seed=42, epoch=epoch,
                                                        sample_id="sample_one", role=role)
        # Reverse access order simulates a different worker/shuffle ordering.
        for (epoch, role), expected in reversed(list(first.items())):
            actual = augment_appearance(rgb, seed=42, epoch=epoch, sample_id="sample_one", role=role)
            np.testing.assert_array_equal(actual, expected)
        self.assertGreater(len({image.tobytes() for image in first.values()}), 8)
        self.assertTrue(any(not np.array_equal(first[e, "primary"], first[e, "paired"]) for e in range(12)))
        other = [augment_appearance(rgb, seed=43, epoch=e, sample_id="sample_one") for e in range(12)]
        self.assertTrue(any(not np.array_equal(first[e, "primary"], other[e]) for e in range(12)))

    def test_policy_preserves_input_and_has_clean_anchor_draws(self):
        rgb = gradient_rgb()
        original = rgb.copy()
        identical, changed = 0, 0
        for epoch in range(64):
            result = augment_appearance(rgb, seed=19, epoch=epoch, sample_id="anchor")
            self.assertEqual(result.shape, rgb.shape)
            self.assertEqual(result.dtype, np.float32)
            self.assertTrue(result.flags.c_contiguous)
            self.assertTrue(np.isfinite(result).all())
            self.assertGreaterEqual(float(result.min()), 0.)
            self.assertLessEqual(float(result.max()), 1.)
            self.assertFalse(np.shares_memory(result, rgb))
            if np.array_equal(result, rgb):
                identical += 1
            else:
                changed += 1
        self.assertGreater(identical, 0)
        self.assertGreater(changed, 0)
        np.testing.assert_array_equal(rgb, original)

    def test_invalid_images_policy_and_rng_identity_are_rejected(self):
        kwargs = {"seed": 42, "epoch": 0, "sample_id": "sample"}
        for value in (np.zeros((18, 20, 3), dtype=np.float32),
                      np.zeros((3, 18, 20), dtype=np.uint8),
                      np.full((3, 18, 20), np.nan), np.full((3, 18, 20), 1.01)):
            with self.subTest(kind=str(value.shape), dtype=str(value.dtype)):
                with self.assertRaises(ValueError):
                    augment_appearance(value, **kwargs)
        for field, value in (("policy", "appearance_v2"), ("seed", True), ("seed", -1),
                             ("epoch", .5), ("sample_id", ""), ("role", "validation")):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    augment_appearance(gradient_rgb(), **{**kwargs, field: value})


class AppearanceConfigTests(unittest.TestCase):
    def test_all_four_archived_pilot_config_hashes_are_unchanged(self):
        expected = {
            "unet": "2a9bb4cc9cb6dfba7bb6df9d36625b46e634a7047565ce8102ef3de9189cc42f",
            "ddpm": "e8848d76377195231012c5a4f7bf1cd8b920f9a91fd601c41ca9d7f5a981703a",
            "ldm": "de5801066c33ab6142e3fc601cfd06f7ac600214edc4b571247a50c3a81ed615",
            "dit": "69108ca11b1919d2a1688d5a45d0e102851ccdc0f4d3151e76a1d2962393c40a",
        }
        for family, fingerprint in expected.items():
            with self.subTest(family=family):
                config = experiment_config(family, "pilot")
                self.assertNotIn("appearance_policy", config["data"])
                self.assertEqual(config_fingerprint(config), fingerprint)
                explicit = apply_overrides(config, {"data": {"appearance_policy": "legacy"}})
                self.assertEqual(config_fingerprint(explicit), fingerprint)

    def test_versioned_policy_changes_identity_but_legacy_does_not(self):
        config = experiment_config("unet", "pilot")
        config["data"]["augment"] = True
        before = config_fingerprint(config)
        self.assertEqual(before, "a11166610ca6a697a9a838edf6bcaf85373421f912997cde48b81033a0f4cda0")
        legacy = apply_overrides(config, {"data": {"appearance_policy": "legacy"}})
        updated = apply_overrides(config, {"data": {"appearance_policy": "appearance_v1"}})
        self.assertEqual(config_fingerprint(legacy), before)
        self.assertNotEqual(config_fingerprint(updated), before)
        self.assertEqual(updated["data"]["appearance_policy"], "appearance_v1")
        self.assertNotIn("appearance_policy", config["data"])

    def test_unknown_policy_and_misspelled_override_do_not_silently_disable_augmentation(self):
        base = experiment_config("unet", "pilot")
        for value in (None, "", True, ["appearance_v1"], "appearence_v1"):
            config = copy.deepcopy(base)
            config["data"]["appearance_policy"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_config(config)
        with self.assertRaisesRegex(ValueError, "Unknown experiment setting"):
            apply_overrides(base, {"data": {"appearence_policy": "appearance_v1"}})


class AppearanceDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name) / "pairs"
        generate_dataset(cls.root, terrain_count=6, height_size=16, image_size=32, views=2,
                         styles=("natural", "clay"), seed=19, extent_m=300.)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def dataset(self, *, split="train", policy="appearance_v1", augment=True):
        return ImageTerrainDataset(self.root, split=split, image_size=32, augment=augment,
                                   seed=42, return_style_pair=True, appearance_policy=policy)

    def test_training_augmentation_changes_only_rgb_and_keeps_pair_geometry(self):
        dataset = self.dataset()
        clean = dataset.numpy_sample(0)
        changed_primary, changed_paired = False, False
        partner = dataset.numpy_sample(dataset.style_partner(0))
        np.testing.assert_array_equal(clean["height_m"], partner["height_m"])
        self.assertEqual(clean["camera"], partner["camera"])
        for epoch in range(8):
            dataset.set_epoch(epoch)
            actual = dataset.numpy_training_sample(0)
            for key, value in clean.items():
                if key == "image":
                    continue
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(actual[key], value)
                else:
                    self.assertEqual(actual[key], value)
            self.assertTrue(actual["has_style_pair"])
            changed_primary |= not np.array_equal(actual["image"], clean["image"])
            changed_paired |= not np.array_equal(actual["paired_image"], partner["image"])
        self.assertTrue(changed_primary)
        self.assertTrue(changed_paired)
        np.testing.assert_array_equal(dataset.numpy_sample(0)["image"], clean["image"])

    def test_dataset_restart_replays_exact_primary_and_paired_images(self):
        first, restarted = self.dataset(), self.dataset()
        first.set_epoch(7)
        restarted.set_epoch(7)
        for index in (2, 0, 1):
            a, b = first.numpy_training_sample(index), restarted.numpy_training_sample(index)
            np.testing.assert_array_equal(a["image"], b["image"])
            np.testing.assert_array_equal(a["paired_image"], b["paired_image"])

    def test_validation_test_and_disabled_train_remain_clean(self):
        for split, augment in (("val", True), ("test", True), ("train", False)):
            with self.subTest(split=split, augment=augment):
                dataset = self.dataset(split=split, augment=augment)
                for epoch in (0, 12):
                    dataset.set_epoch(epoch)
                    actual = dataset.numpy_training_sample(0)
                    np.testing.assert_array_equal(actual["image"], dataset.numpy_sample(0)["image"])
                    np.testing.assert_array_equal(actual["paired_image"],
                                                  dataset.numpy_sample(dataset.style_partner(0))["image"])

    def test_legacy_pair_is_clean_and_no_pair_means_ineligible(self):
        dataset = self.dataset(policy="legacy")
        for epoch in (0, 5):
            dataset.set_epoch(epoch)
            actual = dataset.numpy_training_sample(0)
            np.testing.assert_array_equal(actual["paired_image"],
                                          dataset.numpy_sample(dataset.style_partner(0))["image"])
        # A one-style corpus cannot invent a cross-style partner.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "single_style"
            generate_dataset(root, terrain_count=3, height_size=16, image_size=24, views=1,
                             styles=("natural",), seed=5, extent_m=128.)
            single = ImageTerrainDataset(root, image_size=24, augment=True, return_style_pair=True,
                                         appearance_policy="appearance_v1")
            self.assertFalse(single.numpy_training_sample(0)["has_style_pair"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable: tensor adapter not executed")
    def test_torch_loader_receives_the_checked_numpy_training_inputs(self):
        import torch
        dataset = self.dataset()
        dataset.set_epoch(4)
        expected = dataset.numpy_training_sample(0)
        actual = dataset[0]
        for key in ("image", "paired_image", "height", "height_m", "visible_mask", "valid_mask", "water_mask"):
            torch.testing.assert_close(actual[key], torch.from_numpy(expected[key]))


if __name__ == "__main__":
    unittest.main()
