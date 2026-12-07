"""Stage-10 grid, exposure, checkpoint and loss contracts."""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from heightmap_image.config import config_fingerprint
from heightmap_image.data import dataset_fingerprint
from heightmap_image.island_generalization import plan_island_generalization, prepare_island_generalization, train_island_generalization
from heightmap_image.paired_study import paired_candidates, plan_paired_study, train_paired_study
from heightmap_image.paired_views import DistancePairs


class ViewPairTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [
            {"terrain_id": "island", "split": "train", "group_id": "source", "extent_m": 256.,
             "height_size": 32, "height_sha256": f"target-{pose}", "water_level_m": 0., "style_id": style,
             "camera": {"camera_recipe": "paired_distance_v1", "camera_pair_id": pose,
                        "source_yaw_quadrants": pose, "distance_role": role}}
            for pose in (0, 1) for role in ("near", "far") for style in ("natural", "clay", "toon")
        ]

    def test_epoch_bijection_every_style_and_fixed_grid(self):
        rows = self.rows()
        pairs = DistancePairs(rows, 42)
        self.assertEqual(len(pairs), 6)
        for epoch in range(3):
            seen = []
            for i in range(len(pairs)):
                near, far = pairs.indices(i, epoch)
                self.assertEqual(rows[near]["height_sha256"], rows[far]["height_sha256"])
                self.assertEqual(rows[near]["camera"]["distance_role"], "near")
                self.assertEqual(rows[far]["camera"]["distance_role"], "far")
                seen.extend([near, far])
            self.assertEqual(sorted(seen), list(range(len(rows))))
        for i in range(len(pairs)):
            self.assertEqual(len({pairs.indices(i, e)[1] for e in range(3)}), 3)
        self.assertEqual(pairs.entries, DistancePairs(rows, 42).entries)

    def test_corrupt_pair_or_heldout_style_rejected(self):
        for mutation in ({"height_sha256": "other"}, {"style_id": "screenprint"},
                         {"style_id": "natural"}, {"water_level_m": 20.}, {"split": "val"}):
            rows = self.rows()
            rows[1].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                DistancePairs(rows, 0)
        rows = self.rows()
        rows[1]["camera"]["source_yaw_quadrants"] += 1
        with self.assertRaisesRegex(ValueError, "aligned"):
            DistancePairs(rows, 0)
        with self.assertRaisesRegex(ValueError, "every style"):
            DistancePairs(self.rows()[1:], 0)

    def test_real_manifests_parent_identity_and_matched_public_entry_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src/heightmap_image").mkdir(parents=True)
            (root / "pyproject.toml").touch()
            parent = plan_island_generalization(root, profile="smoke", terrain_count=4, benchmark_terrain_count=3)
            prepare_island_generalization(parent, render_workers=1)
            calls = []

            def fake_training(config, *, resume, restart_before_first_epoch, initial_checkpoint=None):
                output = Path(config["output_dir"]) / "checkpoints/last.pt"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(output.parent.parent.name)
                calls.append((initial_checkpoint, config))
                return {"completed": True, "config_fingerprint": config_fingerprint(config),
                        "data_fingerprint": dataset_fingerprint(config["data"]["root"]),
                        "epoch": 1, "global_step": 2, "last_checkpoint": str(output)}

            with patch.dict(sys.modules, {"heightmap_image.training": SimpleNamespace(train_experiment=fake_training)}):
                train_island_generalization(parent)
                plan = plan_paired_study(root)
                self.assertEqual(plan["request"]["rgb_per_epoch"], 4)
                self.assertIsNone(plan["request"]["holdout_style"])
                self.assertEqual(plan["benchmark"]["benchmark_id"], plan["request"]["benchmark_ids"]["crossed"])
                train_paired_study(plan)
                compared = paired_candidates(plan)
            self.assertEqual(set(compared), {"joint09", "control", "paired"})
            self.assertEqual(calls[-1][0], calls[-2][0])
            def common(config):
                cfg = copy.deepcopy(config)
                cfg.pop("output_dir")
                cfg["training"].pop("view_consistency_weight")
                return cfg
            self.assertEqual(common(calls[-1][1]), common(calls[-2][1]))
            Path(compared["paired"]["checkpoint"]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                paired_candidates(plan)
            Path(compared["joint09"]["checkpoint"]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                plan_paired_study(root)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for numerical gradients")
class ViewLossTests(unittest.TestCase):
    def test_both_views_supervised_and_consistency_has_gradients_to_both(self):
        import torch
        from heightmap_image.training import _paired_view_loss

        class Echo:
            def encode_condition(self, image, extent):
                return image

            def regress(self, condition, shape):
                return condition[:, :1]

        near = torch.full((1, 3, 2, 2), 1., requires_grad=True)
        far = torch.full((1, 3, 2, 2), 3., requires_grad=True)
        batch = {"image": near, "far_image": far, "height": torch.zeros(1, 1, 2, 2),
                 "extent_m": torch.tensor([512.]), "valid_mask": torch.ones(1, 1, 2, 2, dtype=torch.bool)}
        for weight in (0., .15):
            cfg = {"training": {"view_consistency_weight": weight, "gradient_weight": 0.}}
            loss = _paired_view_loss(Echo(), batch, cfg, {"std_m": 10.}, "cpu")
            self.assertAlmostEqual(loss.item(), 2. + 2.*weight, places=6)
            a, b = torch.autograd.grad(loss, (near, far))
            self.assertAlmostEqual(a.sum().item(), .5-weight, places=6)
            self.assertAlmostEqual(b.sum().item(), .5+weight, places=6)


if __name__ == "__main__":
    unittest.main()
