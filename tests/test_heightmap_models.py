"""Math/shape/gradient checks for the optional Torch models; never download weights.

If PyTorch is absent these tests are explicitly SKIPPED, not called successful
model verification. Data-only tests remain importable without the ML extra.
"""

from __future__ import annotations

import math
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True
    from heightmap_ml.diffusion import DiffusionSchedule
    from heightmap_ml.losses import kl_divergence, masked_gradient_l1, masked_l1, masked_mse
    from heightmap_ml.models import ConditionalUNet, DiT, TerrainVAE, UNetRegressor


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: install the ML dependencies to execute model checks")
class ModelShapeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.cond = torch.randn(2, 4, 16, 24)
        self.cond[:, 1] = 1.0
        self.cond[:, 3] = 0.0
        self.target = torch.randn(2, 1, 16, 24)
        self.mask = torch.ones_like(self.target, dtype=torch.bool)
        self.t = torch.tensor([2, 7], dtype=torch.long)

    def check_gradients(self, model, loss):
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in gradients))
        self.assertTrue(any(torch.count_nonzero(grad).item() > 0 for grad in gradients))

    def test_regressor_initially_reproduces_coarse_and_learns_a_correction(self):
        model = UNetRegressor(base_channels=8, channel_mults=(1, 2), num_res_blocks=1)
        predicted = model(self.cond)
        self.assertEqual(predicted.shape, self.target.shape)
        torch.testing.assert_close(predicted, self.cond[:, :1])
        self.check_gradients(model, masked_l1(predicted, self.target, self.mask))

    def test_pixel_unet_noise_shape_zero_head_and_gradient(self):
        model = ConditionalUNet(base_channels=8, channel_mults=(1, 2), num_res_blocks=1)
        prediction = model(self.target, self.t, self.cond)
        self.assertEqual(prediction.shape, self.target.shape)
        self.assertEqual(torch.count_nonzero(prediction).item(), 0)
        self.check_gradients(model, masked_mse(prediction, torch.randn_like(prediction), self.mask))

    def test_latent_vae_and_denoiser_preserve_shapes_and_have_finite_gradients(self):
        vae = TerrainVAE(latent_channels=2, base_channels=8)
        recon, mu, logvar = vae(self.target)
        self.assertEqual(mu.shape, (2, 2, 4, 6))
        self.assertEqual(logvar.shape, mu.shape)
        self.assertEqual(recon.shape, self.target.shape)
        self.check_gradients(vae, masked_l1(recon, self.target, self.mask) + 1e-4 * kl_divergence(mu, logvar))
        latent_condition = torch.nn.functional.interpolate(self.cond, size=mu.shape[-2:], mode="nearest")
        denoiser = ConditionalUNet(in_channels=2, base_channels=8, channel_mults=(1, 2), num_res_blocks=1)
        prediction = denoiser(mu.detach(), self.t, latent_condition)
        self.assertEqual(prediction.shape, mu.shape)
        self.check_gradients(denoiser, masked_mse(prediction, torch.randn_like(prediction), torch.ones_like(prediction)))

    def test_vae_sampling_can_be_reproduced_and_mean_decode_is_deterministic(self):
        model = TerrainVAE(latent_channels=2, base_channels=8).eval()
        mu, logvar = model.encode(self.target)
        first = model.reparameterize(mu, logvar, torch.Generator().manual_seed(101))
        again = model.reparameterize(mu, logvar, torch.Generator().manual_seed(101))
        other = model.reparameterize(mu, logvar, torch.Generator().manual_seed(102))
        torch.testing.assert_close(first, again)
        self.assertFalse(torch.equal(first, other))
        torch.testing.assert_close(model(self.target, sample_posterior=False)[0], model.decode(mu))

    def test_dit_zero_initialization_rectangular_unpatchify_and_gradient(self):
        model = DiT(hidden_size=32, depth=2, num_heads=4, patch_size=4)
        prediction = model(self.target, self.t, self.cond)
        self.assertEqual(prediction.shape, self.target.shape)
        self.assertEqual(torch.count_nonzero(prediction).item(), 0)
        for block in model.blocks:
            self.assertEqual(torch.count_nonzero(block.modulation[-1].weight).item(), 0)
        self.check_gradients(model, masked_mse(prediction, torch.randn_like(prediction), self.mask))

    def test_models_fail_explicitly_on_incompatible_shapes(self):
        unet = ConditionalUNet(base_channels=8, channel_mults=(1, 2, 4))
        with self.assertRaises(ValueError):
            unet(torch.randn(1, 1, 15, 16), torch.tensor([0]), torch.randn(1, 4, 15, 16))
        with self.assertRaises(ValueError):
            DiT(hidden_size=32, depth=1, patch_size=4)(self.target, self.t, self.cond[:, :3])
        with self.assertRaises(ValueError):
            TerrainVAE(base_channels=8).encode(torch.randn(1, 1, 15, 16))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: diffusion math checks were not executed")
class DiffusionMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_cosine_schedule_matches_its_formula_and_is_monotone(self):
        schedule = DiffusionSchedule(timesteps=32)
        self.assertTrue(torch.all(schedule.betas > 0).item())
        self.assertTrue(torch.all(schedule.betas < 1).item())
        self.assertTrue(torch.all(schedule.alphas_cumprod[1:] < schedule.alphas_cumprod[:-1]).item())
        alpha0 = math.cos((0.0 + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha1 = math.cos((1 / 32 + 0.008) / 1.008 * math.pi / 2) ** 2
        self.assertAlmostEqual(float(schedule.betas[0]), 1 - alpha1 / alpha0, places=6)
        self.assertAlmostEqual(float(schedule.betas[-1]), 0.999, places=6)

    def test_q_sample_can_be_inverted_with_known_noise(self):
        schedule = DiffusionSchedule(timesteps=32)
        clean = torch.randn(3, 1, 8, 8) * 3
        eps = torch.randn_like(clean)
        t = torch.tensor([0, 7, 31])
        noisy = schedule.q_sample(clean, t, eps)
        recovered = schedule.predict_x0(noisy, t, eps)
        torch.testing.assert_close(recovered, clean, atol=2e-3, rtol=1e-4)

    def test_ddim_oracle_reconstructs_unclipped_heights_and_clean_endpoint(self):
        schedule = DiffusionSchedule(timesteps=32)
        target = torch.full((1, 1, 8, 8), 4.5)

        class Oracle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visited = []

            def forward(self, x, t, cond):
                self.visited.append(int(t[0]))
                a = schedule.alphas_cumprod[t].reshape(-1, 1, 1, 1)
                return (x - a.sqrt() * target) / (1 - a).sqrt()

        oracle = Oracle().train()
        cond = torch.zeros(1, 4, 8, 8)
        sample = schedule.sample(oracle, cond, target.shape, steps=5, initial_noise=torch.randn_like(target))
        torch.testing.assert_close(sample, target, atol=1e-3, rtol=1e-4)
        self.assertEqual(oracle.visited[0], 31)
        self.assertEqual(oracle.visited[-1], 0)
        self.assertEqual(len(oracle.visited), 5)
        self.assertTrue(oracle.training)
        self.assertTrue(torch.all(sample > 1).item())
        one_step = schedule.sample(oracle, cond, target.shape, steps=1, initial_noise=torch.randn_like(target))
        torch.testing.assert_close(one_step, target, atol=1e-3, rtol=1e-4)
        self.assertEqual(oracle.visited[-1], 31)

    def test_sampling_seed_is_repeatable_and_cfg_receives_empty_presence_masks(self):
        schedule = DiffusionSchedule(timesteps=16)

        class RecordingZero(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conditions = []

            def forward(self, x, t, cond):
                self.conditions.append(cond.clone())
                return torch.zeros_like(x)

        model = RecordingZero()
        cond = torch.ones(1, 4, 8, 8)
        a = schedule.sample(model, cond, (1, 1, 8, 8), steps=3, guidance_scale=2,
                            generator=torch.Generator().manual_seed(8))
        b = schedule.sample(model, cond, (1, 1, 8, 8), steps=3, guidance_scale=2,
                            generator=torch.Generator().manual_seed(8))
        torch.testing.assert_close(a, b)
        self.assertTrue(any(torch.count_nonzero(c).item() == 0 for c in model.conditions))
        self.assertTrue(any(torch.all(c == 1).item() for c in model.conditions))
        self.assertEqual(schedule.ddim_timesteps(1).tolist(), [15])
        with self.assertRaises(ValueError):
            schedule.ddim_timesteps(17)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: masked-loss gradient checks were not executed")
class TerrainLossTests(unittest.TestCase):
    def test_nan_outside_mask_is_safe_for_values_and_gradients(self):
        predicted = torch.tensor([[[[1.0, float("nan")], [3.0, 4.0]]]], requires_grad=True)
        target = torch.tensor([[[[0.0, float("nan")], [0.0, 0.0]]]])
        mask = torch.tensor([[[[True, False], [True, True]]]])
        mse = masked_mse(predicted, target, mask)
        self.assertAlmostEqual(float(mse), 26 / 3, places=5)
        gradient = masked_gradient_l1(predicted, target, mask, spacing=2.0, height_scale=10.0)
        self.assertAlmostEqual(float(gradient), 7.5, places=5)
        (mse + gradient).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all().item())
        self.assertEqual(float(predicted.grad[0, 0, 0, 1]), 0)

    def test_all_invalid_support_returns_differentiable_zero(self):
        predicted = torch.full((1, 1, 3, 3), float("nan"), requires_grad=True)
        target = predicted.detach().clone()
        mask = torch.zeros_like(predicted, dtype=torch.bool)
        loss = masked_l1(predicted, target, mask) + masked_mse(predicted, target, mask) + masked_gradient_l1(predicted, target, mask)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.all(predicted.grad == 0).item())

    def test_analytic_kl_uses_mean_reduction_and_clamped_log_variance(self):
        zeros = torch.zeros(2, 4, 3, 3)
        self.assertEqual(float(kl_divergence(zeros, zeros)), 0.0)
        self.assertAlmostEqual(float(kl_divergence(torch.ones_like(zeros), zeros)), 0.5, places=6)
        self.assertTrue(torch.isfinite(kl_divergence(zeros, torch.full_like(zeros, 1e4))).item())


if __name__ == "__main__":
    unittest.main()
