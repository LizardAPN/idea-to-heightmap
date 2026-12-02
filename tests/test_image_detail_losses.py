"""Legacy fingerprints and numerical supervision/telemetry checks for UNet."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from heightmap_image.config import apply_overrides, config_fingerprint, experiment_config, validate_config

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True
    from heightmap_image.detail_losses import masked_multiscale_l1, physical_normal_loss
    from heightmap_image.models import build_system
    from heightmap_image.synthetic import generate_dataset
    from heightmap_image.training import _loss, physical_gradient_loss, train_experiment


class DetailConfigurationTests(unittest.TestCase):
    def test_historical_pilot_fingerprint_is_unchanged(self):
        config = experiment_config("unet", "pilot")
        self.assertEqual(config_fingerprint(config),
                         "2a9bb4cc9cb6dfba7bb6df9d36625b46e634a7047565ce8102ef3de9189cc42f")
        self.assertNotIn("multiscale_weight", validate_config(config)["training"])
        self.assertNotIn("normal_weight", validate_config(config)["training"])

    def test_zero_optional_weights_have_legacy_identity(self):
        config = experiment_config("unet", "pilot")
        changed = apply_overrides(config, {"training": {
            "multiscale_weight": 0., "multiscale_factors": [2, 4, 8], "normal_weight": 0.}})
        self.assertEqual(config_fingerprint(config), config_fingerprint(changed))
        self.assertNotIn("multiscale_weight", config["training"])

    def test_active_weights_and_scales_change_identity(self):
        base = experiment_config("unet", "pilot")
        active = apply_overrides(base, {"training": {"multiscale_weight": .1}})
        explicit = apply_overrides(active, {"training": {"multiscale_factors": [2, 4]}})
        self.assertEqual(config_fingerprint(active), config_fingerprint(explicit))
        self.assertNotEqual(config_fingerprint(active), config_fingerprint(base))
        other = apply_overrides(active, {"training": {"multiscale_factors": [2, 8]}})
        self.assertNotEqual(config_fingerprint(active), config_fingerprint(other))
        normal = apply_overrides(base, {"training": {"normal_weight": .05}})
        self.assertNotEqual(config_fingerprint(normal), config_fingerprint(base))

    def test_weights_scales_and_family_are_validated(self):
        config = experiment_config("unet", "pilot")
        for key in ("multiscale_weight", "normal_weight"):
            for value in (-1, True, float("nan")):
                with self.assertRaises(ValueError):
                    apply_overrides(config, {"training": {key: value}})
        for factors in ([], [1], [2, 2], [2.], [128], "2,4"):
            with self.assertRaises(ValueError):
                apply_overrides(config, {"training": {"multiscale_factors": factors}})
        for family in ("ddpm", "ldm", "dit"):
            with self.assertRaisesRegex(ValueError, "only for UNet"):
                apply_overrides(experiment_config(family), {"training": {"normal_weight": .05}})

    def test_pilot_dino_s_supports_128_256_without_encoder_upgrade(self):
        for resolution in (128, 256):
            config = apply_overrides(experiment_config("unet", "pilot"), {
                "data": {"height_size": resolution}, "encoder": {"token_grid": 16}})
            self.assertEqual(config["encoder"]["name"], "dinov2_vits14")
            self.assertEqual(config["training"]["style_consistency_weight"], 0.)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: detail-loss gradients/high-resolution forward/training checks not executed")
class DetailNumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_constant_offset_is_preserved_with_masked_and_odd_blocks(self):
        prediction = torch.full((1, 1, 5, 7), 3., requires_grad=True)
        target = torch.zeros_like(prediction)
        valid = torch.ones_like(prediction, dtype=torch.bool)
        valid[..., 1:4, 2:5] = False
        with torch.no_grad():
            prediction[~valid] = float("nan")
            target[~valid] = float("nan")
        loss = masked_multiscale_l1(prediction, target, valid, (2, 4))
        torch.testing.assert_close(loss, torch.tensor(3.))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(torch.all(prediction.grad[~valid] == 0))
        self.assertGreater(float(prediction.grad[valid].abs().sum()), 0.)

    def test_empty_masks_give_differentiable_zero_without_fake_observations(self):
        prediction = torch.full((1, 1, 8, 8), float("nan"), requires_grad=True)
        valid = torch.zeros_like(prediction, dtype=torch.bool)
        loss = masked_multiscale_l1(prediction, prediction.detach(), valid)
        normal = physical_normal_loss(prediction, prediction.detach(), valid, 64., 1.)
        torch.testing.assert_close(loss + normal, torch.tensor(0.))
        (loss + normal).backward()
        self.assertTrue(torch.all(prediction.grad == 0))

    def test_normal_loss_has_known_angle_and_physical_scale_at_different_resolutions(self):
        for size in (9, 17, 65):
            prediction = torch.linspace(0, 4, size).repeat(size, 1)[None, None]
            target = torch.zeros_like(prediction)
            valid = torch.ones_like(prediction, dtype=torch.bool)
            # std=2 m converts the normalized 0..4 ramp over 8 m to slope one.
            loss = physical_normal_loss(prediction, target, valid, 8., 2.)
            self.assertAlmostEqual(float(loss), 1 - 1 / math.sqrt(2), places=6)
            flat_offset = physical_normal_loss(target + 100, target, valid, 8., 2.)
            self.assertEqual(float(flat_offset), 0.)

    def test_normal_loss_ignores_nan_holes_and_has_finite_gradients(self):
        prediction = torch.linspace(0, 8, 9).repeat(9, 1)[None, None].clone().requires_grad_()
        target = torch.zeros_like(prediction)
        valid = torch.ones_like(prediction, dtype=torch.bool)
        valid[..., 3:6, 3:6] = False
        with torch.no_grad():
            prediction[~valid] = float("nan")
            target[~valid] = float("nan")
        loss = physical_normal_loss(prediction, target, valid, 8., 1.)
        self.assertAlmostEqual(float(loss), 1 - 1 / math.sqrt(2), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(torch.all(prediction.grad[~valid] == 0))

    def test_training_objective_includes_only_explicit_new_terms(self):
        prediction = torch.linspace(0, 2, 8).repeat(8, 1)[None, None].requires_grad_()
        batch = {"height": torch.zeros_like(prediction), "valid_mask": torch.ones_like(prediction, dtype=torch.bool),
                 "image": torch.ones(1, 3, 32, 32), "extent_m": torch.tensor([64.])}
        class KnownPrediction:
            def encode_condition(self, image, extent, **kwargs):
                return {"image": image, "extent": extent}
            def regress(self, condition, shape):
                return prediction
        config = experiment_config("unet", "smoke")
        original = _loss(KnownPrediction(), None, batch, config, {"std_m": 20.}, "cpu", "train", True, 1.)
        active = apply_overrides(config, {"training": {"multiscale_weight": .1, "normal_weight": .05}})
        actual = _loss(KnownPrediction(), None, batch, active, {"std_m": 20.}, "cpu", "train", True, 1.)
        expected = original + .1 * masked_multiscale_l1(prediction, batch["height"], batch["valid_mask"])
        expected += .05 * physical_normal_loss(prediction, batch["height"], batch["valid_mask"], batch["extent_m"], 20.)
        torch.testing.assert_close(actual, expected)
        zero = apply_overrides(config, {"training": {"multiscale_weight": 0., "normal_weight": 0.}})
        torch.testing.assert_close(original, _loss(KnownPrediction(), None, batch, zero,
                                   {"std_m": 20.}, "cpu", "train", True, 1.))

    def test_unet_128_and_256_forward_and_gradient_with_16_by_16_tokens(self):
        config = apply_overrides(experiment_config("unet", "smoke"), {
            "data": {"image_size": 128, "height_size": 256}, "encoder": {"token_grid": 16},
            "model": {"channel_mults": [1, 2, 4], "attention_levels": [2]}})
        system = build_system(config)
        image = torch.rand(1, 3, 128, 128)
        for resolution in (128, 256):
            condition = system.encode_condition(image, torch.tensor([1024.]))
            self.assertEqual(condition["tokens"].shape[1], 256)
            prediction = system.regress(condition, (resolution, resolution))
            self.assertEqual(tuple(prediction.shape), (1, 1, resolution, resolution))
            self.assertTrue(torch.isfinite(prediction).all())
            prediction.mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in system.parameters() if p.grad is not None))
            system.zero_grad(set_to_none=True)

    def test_real_training_records_optimizer_steps_and_cpu_memory_is_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generate_dataset(root / "data", terrain_count=3, height_size=16, image_size=32,
                             views=1, styles=("clay",), seed=192, extent_m=128.)
            config = experiment_config("unet", "smoke", dataset_dir=root / "data", output_dir=root / "run")
            config = apply_overrides(config, {"data": {"height_size": 16, "image_size": 32},
                "training": {"device": "cpu", "amp": False, "multiscale_weight": .1, "normal_weight": .05}})
            result = train_experiment(config)
            history = json.loads((root / "run/history.json").read_text())
            self.assertTrue(result["completed"])
            self.assertEqual(sum(row["optimizer_steps"] for row in history), result["global_step"])
            self.assertIsNone(result["resources"]["cuda_peak_allocated_bytes"])
            self.assertIsNone(result["resources"]["cuda_peak_reserved_bytes"])
            self.assertEqual(result["resources"]["cuda_epochs_measured"], 0)
            self.assertEqual(result["resources"]["logged_epoch_seconds"], sum(row["seconds"] for row in history))


if __name__ == "__main__":
    unittest.main()
