"""Model and sampling contracts for perspective RGB -> terrain experiments.

No test downloads code or weights. Torch absence produces explicit skips; a
syntax check is not described as successful optimization or model validation.
"""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True
    from heightmap_image.encoders import DEFAULT_DINO_REPO, SpatialImageEncoder
    from heightmap_image.models import build_system, resize_geometry, unconditional_condition
    from heightmap_image.diffusion import DiffusionSchedule, image_ddim_sample


def tiny_config(family="ddpm"):
    return {
        "family": family,
        "encoder": {"name": "tiny", "token_dim": 32, "token_grid": 4, "freeze": False},
        # Factory explicitly selects applicable keys from this common schema.
        "model": {"base_channels": 8, "channel_mults": [1, 2], "num_res_blocks": 1,
                  "attention_heads": 2, "attention_levels": [1], "hidden_size": 32,
                  "depth": 2, "num_heads": 2, "patch_size": 2, "mlp_ratio": 2., "dropout": 0.},
        "vae": {"base_channels": 8, "latent_channels": 2},
    }


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: image model optimization/gradient checks not executed")
class ImageModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        self.image = torch.rand(2, 3, 32, 32)
        self.extent = torch.tensor([1024., 2048.])

    def test_all_four_families_have_expected_shapes_and_finite_learning_signal(self):
        for family in ("unet", "ddpm", "ldm", "dit"):
            with self.subTest(family=family):
                model = build_system(tiny_config(family))
                condition = model.encode_condition(self.image, self.extent)
                expected_shape = (2, 2, 8, 8) if family in ("ldm", "dit") else (2, 1, 32, 32)
                self.assertEqual(model.noise_shape(2, 32), expected_shape)
                if family == "unet":
                    prediction = model.regress(condition, 32)
                else:
                    prediction = model.predict(torch.randn(expected_shape), torch.tensor([2, 5]), condition)
                self.assertEqual(tuple(prediction.shape), expected_shape)
                self.assertTrue(torch.isfinite(prediction).all().item())
                # Epsilon/correction output starts at zero; this is intentional.
                self.assertEqual(torch.count_nonzero(prediction).item(), 0)
                (prediction - torch.randn_like(prediction)).square().mean().backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
                self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in gradients))
                self.assertEqual(model.uses_latent, family in ("ldm", "dit"))

    def test_image_and_requested_extent_are_connected_to_the_unet_output(self):
        model = build_system(tiny_config("unet")).eval()
        # Reveal the condition path through the deliberately zero-initialized
        # final head, without relying on stochastic optimization convergence.
        torch.nn.init.normal_(model.denoiser.head.weight, std=.02)
        first = model.encode_condition(torch.zeros_like(self.image), 1024.)
        other_image = model.encode_condition(torch.ones_like(self.image), 1024.)
        other_extent = dict(first, extent=torch.full((2,), 2048.))
        p = model.regress(first, 32)
        self.assertGreater(float((p - model.regress(other_image, 32)).abs().max()), 1e-7)
        self.assertGreater(float((p - model.regress(other_extent, 32)).abs().max()), 1e-7)

    def test_latent_dit_cross_attention_is_connected_to_image_tokens(self):
        model = build_system(tiny_config("dit")).eval()
        torch.nn.init.normal_(model.denoiser.head.weight, std=.02)
        for block in model.denoiser.blocks:
            torch.nn.init.normal_(block.modulation[-1].weight, std=.02)
        first = model.encode_condition(torch.zeros_like(self.image), 1024.)
        second = model.encode_condition(torch.ones_like(self.image), 1024.)
        x = torch.randn(model.noise_shape(2, 32))
        t = torch.tensor([1, 3])
        delta = (model.predict(x, t, first) - model.predict(x, t, second)).abs().max()
        self.assertGreater(float(delta), 1e-7)

    def test_latent_autoencoder_has_numeric_height_reconstruction_gradients(self):
        for family in ("ldm", "dit"):
            with self.subTest(family=family):
                model = build_system(tiny_config(family))
                target = torch.randn(2, 1, 32, 32)
                reconstruction, mu, logvar = model.vae(target, sample_posterior=False)
                self.assertEqual(tuple(mu.shape), (2, 2, 8, 8))
                self.assertEqual(tuple(reconstruction.shape), tuple(target.shape))
                loss = (target - reconstruction).abs().mean() + 1e-6 * (mu.square() + logvar.exp() - logvar - 1).mean()
                loss.backward()
                gradients = [p.grad for p in model.vae.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
                self.assertTrue(any(torch.count_nonzero(g).item() for g in gradients))

    def test_dropout_removes_all_observed_conditions_but_retains_extent(self):
        model = build_system(tiny_config())
        geometry = torch.ones(2, 2, 32, 32)
        condition = model.encode_condition(self.image, self.extent, drop_probability=1., geometry=geometry)
        self.assertEqual(torch.count_nonzero(condition["tokens"]).item(), 0)
        self.assertEqual(torch.count_nonzero(condition["geometry"]).item(), 0)
        torch.testing.assert_close(condition["extent"], self.extent)
        populated = model.encode_condition(self.image, self.extent, geometry=geometry)
        absent = unconditional_condition(populated)
        self.assertEqual(torch.count_nonzero(absent["tokens"]).item(), 0)
        self.assertEqual(torch.count_nonzero(absent["geometry"]).item(), 0)
        torch.testing.assert_close(absent["extent"], self.extent)
        # Calling unconditional_condition must not mutate the conditional branch.
        self.assertGreater(torch.count_nonzero(populated["tokens"]).item(), 0)

    def test_sparse_geometry_pooling_preserves_known_height_and_missingness(self):
        geometry = torch.zeros(1, 2, 8, 8)
        geometry[:, 0] = float("nan")
        geometry[0, 0, 2, 2] = 6.
        geometry[0, 1, 2, 2] = 1.
        result = resize_geometry(geometry, torch.zeros(1, 2, 4, 4))
        self.assertTrue(torch.isfinite(result).all().item())
        self.assertAlmostEqual(float(result[0, 0, 1, 1]), 6., places=6)
        self.assertAlmostEqual(float(result[0, 1, 1, 1]), .25, places=6)
        self.assertEqual(torch.count_nonzero(result[:, 1]).item(), 1)
        geometry[0, 0, 2, 2] = float("nan")
        with self.assertRaises(ValueError):
            resize_geometry(geometry, torch.zeros(1, 2, 4, 4))

    def test_frozen_backbone_stays_eval_while_projection_can_learn(self):
        encoder = SpatialImageEncoder({"name": "tiny", "token_dim": 32, "token_grid": 4, "freeze": True})
        encoder.train()
        self.assertFalse(encoder.backbone.training)
        self.assertTrue(encoder.projection.training)
        self.assertFalse(any(p.requires_grad for p in encoder.backbone.parameters()))
        encoder(self.image).square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in encoder.projection.parameters()))
        self.assertTrue(all(p.grad is None for p in encoder.backbone.parameters()))

    def test_invalid_rgb_extent_and_shapes_fail_explicitly(self):
        model = build_system(tiny_config())
        with self.assertRaises(ValueError):
            model.encode_condition(self.image * 3, 1024.)
        with self.assertRaises(ValueError):
            model.encode_condition(self.image, 0.)
        with self.assertRaises(ValueError):
            model.encode_condition(self.image, [1024., 1024., 1024.])
        with self.assertRaises(ValueError):
            model.encode_condition(self.image, 1024., geometry=torch.zeros(2, 1, 8, 8))
        with self.assertRaises(ValueError):
            model.regress(model.encode_condition(self.image, 1024.), 32)

    def test_dino_offline_missing_source_never_calls_hub_or_substitutes_tiny(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch("torch.hub.get_dir", return_value=temporary), patch("torch.hub.load") as load:
                with self.assertRaises(FileNotFoundError):
                    SpatialImageEncoder({"name": "dinov2_vitb14", "repo": DEFAULT_DINO_REPO,
                                         "allow_download": False})
                self.assertFalse(load.called)
                # Checkpoint reconstruction must refuse a download even if the
                # training configuration allowed one during initial bootstrap.
                with self.assertRaises(FileNotFoundError):
                    SpatialImageEncoder({"name": "dinov2_vitb14", "repo": DEFAULT_DINO_REPO,
                                         "allow_download": True}, initialize_pretrained=False)
                self.assertFalse(load.called)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: image DDIM numerical tests not executed")
class ImageDiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.condition = {"tokens": torch.ones(1, 4, 8), "extent": torch.tensor([1024.]),
                          "geometry": torch.ones(1, 2, 8, 8)}

    def test_ddim_oracle_reaches_clean_endpoint_without_height_clipping(self):
        schedule = DiffusionSchedule(timesteps=32)
        target = torch.full((1, 1, 8, 8), 4.5)

        class Oracle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visited = []
                self.submodule = torch.nn.Dropout(.1)

            def predict(self, x, t, condition):
                self.visited.append(int(t[0]))
                alpha = schedule.alphas_cumprod[t].reshape(-1, 1, 1, 1)
                return (x - alpha.sqrt() * target) / (1 - alpha).sqrt()

        model = Oracle().train()
        model.submodule.eval()
        prediction = image_ddim_sample(model, schedule, self.condition, tuple(target.shape), steps=5,
                                       initial_noise=torch.randn_like(target))
        torch.testing.assert_close(prediction, target, atol=1e-3, rtol=1e-4)
        self.assertEqual(model.visited[0], 31)
        self.assertEqual(model.visited[-1], 0)
        self.assertTrue(model.training)
        self.assertFalse(model.submodule.training)
        self.assertTrue(torch.all(prediction > 1.).item())

    def test_seed_reproducibility_and_classifier_free_condition_contract(self):
        schedule = DiffusionSchedule(timesteps=16)

        class RecordingZero(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conditions = []

            def predict(self, x, t, condition):
                self.conditions.append(condition)
                return torch.zeros_like(x)

        model = RecordingZero()
        shape = (1, 1, 8, 8)
        first = image_ddim_sample(model, schedule, self.condition, shape, steps=3, guidance_scale=2.,
                                 generator=torch.Generator().manual_seed(9))
        again = image_ddim_sample(model, schedule, self.condition, shape, steps=3, guidance_scale=2.,
                                 generator=torch.Generator().manual_seed(9))
        torch.testing.assert_close(first, again)
        missing = [c for c in model.conditions if torch.count_nonzero(c["tokens"]).item() == 0]
        self.assertTrue(missing)
        self.assertTrue(all(torch.count_nonzero(c["geometry"]).item() == 0 for c in missing))
        self.assertTrue(all(float(c["extent"][0]) == 1024. for c in missing))

    def test_sampler_restores_modes_if_denoiser_fails(self):
        class Failing(torch.nn.Module):
            def predict(self, x, t, condition):
                raise RuntimeError("intentional test failure")

        model = Failing().train()
        with self.assertRaises(RuntimeError):
            image_ddim_sample(model, DiffusionSchedule(timesteps=4), self.condition, (1, 1, 8, 8), steps=2)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
