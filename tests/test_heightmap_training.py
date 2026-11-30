"""Contracts, physically reversible export and real small-model integration."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from heightmap_ml.conditioning import build_condition, load_condition, save_condition
from heightmap_ml.config import config_fingerprint, load_experiment, validate_experiment
from heightmap_ml.export import export_unity
from heightmap_ml.smoke import create_synthetic_dataset, smoke_config

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ExperimentContractTests(unittest.TestCase):
    def test_all_four_committed_configs_are_valid(self):
        root = Path(__file__).resolve().parents[1]
        for family in ("unet", "ddpm", "ldm", "dit"):
            config = load_experiment(root / f"configs/experiments/{family}.yaml")
            self.assertEqual(config["family"], family)
            self.assertEqual(config["conditioning"]["coarse_factor"], 32)

    def test_invalid_scheduler_or_model_config_fails_before_training(self):
        for options in ({"diffusion": {"sampling_steps": 1001}}, {"model": {"base_channels": 2}},
                        {"conditioning": {"coarse_dropout": 2}}, {"vae": {"base_channels": 1}},
                        {"training": {"limit_train_batches": 0}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_experiment({"family": "unet", **options})

    def test_resume_fingerprint_rejects_semantic_changes(self):
        config = validate_experiment({"family": "ddpm"})
        signature = config_fingerprint(config)
        changed = validate_experiment(config)
        changed["training"]["device"] = "cpu"
        changed["data"]["processed"] = "relocated/data"
        self.assertEqual(signature, config_fingerprint(changed))
        changed["conditioning"]["anchor_count"] += 1
        self.assertNotEqual(signature, config_fingerprint(changed))

    def test_controls_are_deterministic_and_anchor_values_are_exact(self):
        height = np.arange(32 * 32, dtype=np.float32).reshape(1, 32, 32)
        valid = np.ones_like(height, dtype=bool)
        cfg = {"coarse_factor": 4, "anchor_count": 7, "coarse_dropout": 0, "anchor_dropout": 0}
        a = build_condition(height, valid, cfg, np.random.default_rng(17), False)
        b = build_condition(height, valid, cfg, np.random.default_rng(17), False)
        np.testing.assert_array_equal(a, b)
        mask = a[3].astype(bool)
        self.assertEqual(mask.sum(), 7)
        np.testing.assert_array_equal(a[2][mask], height[0][mask])

    def test_physical_zero_is_known_and_unknown_anchors_do_not_leak_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            anchor = np.full((32, 32), np.nan, dtype=np.float32)
            mask = np.zeros((32, 32), dtype=bool)
            anchor[3, 4], mask[3, 4] = 0, True
            path = save_condition(Path(directory) / "input.npz", coarse_height_m=np.zeros((4, 4)),
                                  anchor_height_m=anchor, anchor_mask=mask)
            cond = load_condition(path, (32, 32), {"mean_m": 50, "std_m": 10})
            self.assertTrue(np.isfinite(cond).all())
            self.assertTrue((cond[1] == 1).all())
            self.assertEqual(cond[0, 0, 0], -5)
            self.assertEqual(cond[2, 3, 4], -5)
            self.assertEqual(cond[3, 3, 4], 1)
            self.assertEqual(cond[3, 0, 0], 0)

    def test_unity_export_keeps_physical_range_orientation_and_center_span(self):
        with tempfile.TemporaryDirectory() as directory:
            yy, xx = np.mgrid[:33, :33]
            height = -20 + yy.astype(np.float32) * 3 + xx
            meta = export_unity(height, directory, resolution_m=4, base_height_m=-30, terrain_height_m=200)
            raw = np.fromfile(Path(directory) / "heightmap.raw", dtype="<u2").reshape(33, 33)
            restored = np.flipud(raw.astype(np.float64)) / 65535 * 200 - 30
            np.testing.assert_allclose(restored, height, atol=200 / 65535 / 2 + 1e-7)
            self.assertEqual(meta["terrain_size_x_m"], 128)
            self.assertEqual(meta["source_pixel_footprint_m"], 132)
            self.assertEqual(raw.size * 2, (Path(directory) / "heightmap.raw").stat().st_size)

    def test_unity_export_rejects_silent_clipping(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                export_unity(np.full((33, 33), 100), directory, resolution_m=4, base_height_m=0, terrain_height_m=50)
            self.assertFalse((Path(directory) / "heightmap.raw").exists())


@unittest.skipUnless(HAS_TORCH, "PyTorch missing: actual training/gradient/sampling tests were NOT executed")
class TrainingIntegrationTests(unittest.TestCase):
    def test_all_four_models_train_reload_sample_evaluate_and_resume(self):
        from heightmap_ml.smoke import run_smoke
        from heightmap_ml.training import train
        from heightmap_data.download import sha256_file
        with tempfile.TemporaryDirectory() as directory:
            result = run_smoke(directory)
            self.assertEqual(len(result["models"]), 4)
            for item in result["models"]:
                self.assertTrue(item["finite_validation_objective"])
                self.assertTrue(item["sampled_metrics_finite"])
                self.assertEqual(item["raw_bytes"], 33 * 33 * 2)
            root = Path(directory)
            last = root / "ldm/checkpoints/last.pt"
            before = sha256_file(last)
            config = smoke_config("ldm", root / "synthetic_data", root / "ldm")
            with self.assertRaisesRegex(ValueError, "latest"):
                train(config, root, resume=root / "ldm/checkpoints/vae_best.pt")
            self.assertEqual(before, sha256_file(last))

    def test_resuming_epoch_checkpoint_matches_uninterrupted_cpu_training(self):
        import torch
        from heightmap_ml.training import train
        from heightmap_ml.system import load_checkpoint
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data = create_synthetic_dataset(root / "data")
                uninterrupted = smoke_config("ddpm", data, root / "full", epochs=2)
                first = train(uninterrupted, root)
                interrupted = smoke_config("ddpm", data, root / "resumed", epochs=2)
                with mock.patch("heightmap_ml.training._append_history", side_effect=RuntimeError("simulated interruption")):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        train(interrupted, root)
                second = train(interrupted, root, resume=root / "resumed/checkpoints/last.pt")
                a, b = load_checkpoint(first["last_checkpoint"]), load_checkpoint(second["last_checkpoint"])
                for key in a["model"]:
                    self.assertTrue(torch.equal(a["model"][key], b["model"][key]), key)
                for key in a["ema"]:
                    self.assertTrue(torch.equal(a["ema"][key], b["ema"][key]), key)
                self.assertEqual(a["global_step"], b["global_step"])
        finally:
            torch.set_num_threads(previous_threads)

    def test_dataset_change_blocks_resume(self):
        from heightmap_ml.training import train
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = create_synthetic_dataset(root / "data")
            config = smoke_config("unet", data, root / "run")
            trained = train(config, root)
            normalization_path = data / "normalization.json"
            normalization = json.loads(normalization_path.read_text())
            normalization["mean_m"] += 1
            normalization_path.write_text(json.dumps(normalization))
            with self.assertRaisesRegex(ValueError, "identical"):
                train(config, root, resume=Path(trained["last_checkpoint"]))


if __name__ == "__main__":
    unittest.main()
