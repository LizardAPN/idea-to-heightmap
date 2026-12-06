"""Stage 09 opt-in data, metric and learnable condition contracts."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from heightmap_image.appearance import augment_appearance
from heightmap_image.config import apply_overrides, config_fingerprint, experiment_config
from heightmap_image.island_water import water_region_labels, water_topology_metrics


class WaterMetricsTests(unittest.TestCase):
    def setUp(self):
        self.h = np.full((45, 45), -10., dtype=np.float32)
        self.h[3:-3, 3:-3] = 8.
        self.h[3:20, 21:26] = -5.      # ocean-connected inlet
        self.h[28:32, 10:14] = -8.     # enclosed 1,600 m² lake
        self.h[33, 33] = -3.           # below 256 m² cutoff
        self.mask = np.ones_like(self.h, dtype=bool)

    def metrics(self, pred):
        return water_topology_metrics(pred, self.h, self.mask, extent_m=440, water_level_m=0.)

    def test_lakes_and_channels_have_distinct_coverage(self):
        good = self.metrics(self.h)
        self.assertEqual(good["lake_recall"], 1.)
        self.assertEqual(good["lake_precision"], 1.)
        self.assertEqual(good["lake_target_count"], 1)
        self.assertGreater(good["bay_target_nodes"], 0)
        self.assertEqual(good["bay_ocean_recall"], 1.)
        sealed = self.h.copy()
        sealed[4, 21:26] = 1.
        changed = self.metrics(sealed)
        self.assertLess(changed["bay_ocean_recall"], 1.)
        self.assertGreater(changed["land_fraction_bias"], 0.)
        drained = self.h.copy()
        drained[28:32, 10:14] = 1.
        drained = self.metrics(drained)
        self.assertEqual(drained["lake_recall"], 0.)
        self.assertIsNone(drained["lake_precision"])
        self.assertEqual(drained["lake_mask_iou"], 0.)

    def test_water_groups_unknown_and_partial_maps(self):
        labels = water_region_labels(self.h, self.mask, extent_m=440, water_level_m=0.)
        self.assertEqual(labels[29, 11], 2)
        self.assertEqual(labels[33, 33], 1)
        self.assertEqual(labels[15, 24], 1)
        missing = water_topology_metrics(self.h, self.h, self.mask, extent_m=440, water_level_m=None)
        self.assertIsNone(missing["land_fraction_bias"])
        self.mask[10, 11] = False
        partial = self.metrics(self.h)
        self.assertIsNone(partial["lake_recall"])
        self.assertEqual(partial["land_fraction_bias"], 0.)
        labels = water_region_labels(self.h, self.mask, extent_m=440, water_level_m=0.)
        self.assertEqual(labels[10, 11], 255)
        self.assertEqual(labels[29, 11], 1)

    def test_outside_water_has_no_lake_recall(self):
        height = np.zeros((5, 5))
        for level in (20., -5.):
            with self.subTest(level=level):
                scores = water_topology_metrics(height, height, np.ones_like(height), extent_m=100., water_level_m=level)
                self.assertIsNone(scores["lake_recall"])
                self.assertIsNone(scores["bay_ocean_recall"])

    def test_water_bce_and_fusion_are_separate_config_changes(self):
        base = experiment_config("unet", "smoke")
        fp = config_fingerprint(base)
        explicit = apply_overrides(base, {"encoder": {"feature_fusion": "last"},
            "training": {"water_weight": 0., "water_temperature_m": 5.}})
        self.assertEqual(fp, config_fingerprint(explicit))
        fusion = apply_overrides(base, {"encoder": {"feature_fusion": "multilevel"}})
        water = apply_overrides(base, {"training": {"water_weight": .1}})
        self.assertEqual(len({config_fingerprint(c) for c in (base, fusion, water)}), 3)
        self.assertEqual(config_fingerprint(water),
                         config_fingerprint(apply_overrides(water, {"training": {"water_temperature_m": 8.}})))
        for invalid in ({"encoder": {"feature_fusion": "typo"}}, {"training": {"water_temperature_m": 0.}}):
            with self.assertRaises(ValueError):
                apply_overrides(base, invalid)
        with self.assertRaises(ValueError):
            apply_overrides(experiment_config("ddpm", "smoke"), {"training": {"water_weight": .1}})

    def test_extra_appearance_keeps_control_draw_and_shape(self):
        image = np.random.default_rng(13).uniform(size=(3, 24, 24)).astype("float32")
        same = []
        for epoch in range(24):
            kwargs = dict(seed=42, epoch=epoch, sample_id="island")
            control = augment_appearance(image, **kwargs, policy="appearance_v1")
            styled = augment_appearance(image, **kwargs, policy="illustration_v1")
            np.testing.assert_equal(styled, augment_appearance(image, **kwargs, policy="illustration_v1"))
            self.assertEqual(styled.shape, image.shape)
            self.assertTrue(np.all((styled >= 0) & (styled <= 1)))
            same.append(np.array_equal(styled, control))
        self.assertIn(True, same)
        self.assertIn(False, same)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required to check gradients")
class NumericTests(unittest.TestCase):
    def test_zero_projections_share_baseline_and_receive_gradients(self):
        import torch
        from heightmap_image.encoders import SpatialImageEncoder
        kwargs = dict(name="tiny", token_grid=4, token_dim=32)
        torch.manual_seed(21)
        base = SpatialImageEncoder(kwargs)
        after_base = torch.rand(3)
        torch.manual_seed(21)
        fusion = SpatialImageEncoder({**kwargs, "feature_fusion": "multilevel"})
        self.assertTrue(torch.equal(torch.rand(3), after_base))
        image = torch.rand(2, 3, 32, 32)
        output = fusion(image)
        torch.testing.assert_close(output, base(image), atol=0., rtol=0.)
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in fusion.side_projections))
        SpatialImageEncoder(kwargs).load_state_dict(base.state_dict(), strict=True)

    def test_dino_taps_and_parameter_count(self):
        import torch
        from heightmap_image.encoders import SpatialImageEncoder
        class Stub(torch.nn.Module):
            def get_intermediate_layers(self, image, n, reshape, norm):
                self.called = tuple(n), reshape, norm
                feature = torch.ones(len(image), 384, 2, 2)
                return [feature] * 4
        backbone = Stub()
        with patch("heightmap_image.encoders._dinov2", return_value=backbone):
            fusion = SpatialImageEncoder(dict(name="dinov2_vits14", token_grid=2, token_dim=128, feature_fusion="multilevel"))
        self.assertEqual(tuple(fusion(torch.rand(1, 3, 28, 28)).shape), (1, 4, 128))
        self.assertEqual(backbone.called, ((2, 5, 8, 11), True, True))
        self.assertEqual(sum(x.numel() for x in fusion.side_projections), 147456)

    def test_water_gradients_ignore_unknown_levels(self):
        import torch
        from heightmap_image.island_water import water_region_loss
        pred = torch.zeros(2, 1, 2, 2, requires_grad=True)
        target = torch.tensor([[[[4., 4.], [-4., -8.]]]]).repeat(2, 1, 1, 1)
        labels = torch.tensor([[[[0, 0], [1, 2]]]]).repeat(2, 1, 1, 1)
        levels = torch.tensor([0., float("nan")])
        loss = water_region_loss(pred, target, labels, levels, {"mean_m": 0., "std_m": 10.})
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.all(pred.grad[1] == 0))
        self.assertLess(pred.grad[0, 0, 0, 0], 0.)
        self.assertGreater(pred.grad[0, 0, 1, 1], 0.)
