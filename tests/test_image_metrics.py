"""Known numerical answers and cached-evaluation integrity without Torch."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from heightmap_image.data import sha256_file
from heightmap_image.evaluation import (balanced_indices, compare_experiments,
                                       resolve_sampling_request, verify_evaluation_cache)
from heightmap_image.metrics import aggregate_by_terrain, height_metrics


class MetricMathTests(unittest.TestCase):
    def test_constant_error_has_zero_gradient_and_normal_error(self):
        target = np.zeros((4, 4))
        pred = target+3.
        visible = np.zeros_like(target, dtype=bool)
        visible[:2] = True
        result = height_metrics(pred, target, np.ones_like(visible), extent_m=30, visible_mask=visible)
        self.assertEqual(result["mae_m"], 3.)
        self.assertEqual(result["rmse_m"], 3.)
        self.assertEqual(result["visible_rmse_m"], 3.)
        self.assertEqual(result["hidden_rmse_m"], 3.)
        self.assertEqual(result["visible_pixels"], 8)
        self.assertEqual(result["hidden_pixels"], 8)
        self.assertEqual(result["gradient_mae"], 0.)
        self.assertEqual(result["normal_error_deg"], 0.)

    def test_slope_error_uses_node_spacing_and_angle(self):
        target = np.zeros((3, 3))
        pred = np.tile([0., 10., 20.], (3, 1))
        result = height_metrics(pred, target, np.ones_like(target, dtype=bool), extent_m=20.)
        self.assertAlmostEqual(result["gradient_mae"], .5)
        self.assertAlmostEqual(result["normal_error_deg"], 45.)
        self.assertAlmostEqual(result["rmse_m"], np.sqrt(500/3))

    def test_nodata_does_not_make_false_cliffs(self):
        target = np.ones((3, 3))*10
        pred = target.copy()
        valid = np.ones_like(target, dtype=bool)
        valid[1, 1] = False
        target[1, 1] = np.nan
        pred[1, 1] = -999999
        result = height_metrics(pred, target, valid, extent_m=20, visible_mask=valid)
        self.assertEqual(result["rmse_m"], 0.)
        self.assertEqual(result["gradient_mae"], 0.)
        self.assertIsNone(result["hidden_rmse_m"])
        self.assertEqual(result["hidden_pixels"], 0)

    def test_macro_aggregation_does_not_weight_more_views_more(self):
        rows = [{"terrain_id": "a", "rmse_m": 0.}]*5+[{"terrain_id": "b", "rmse_m": 10.}]
        result = aggregate_by_terrain(rows)
        self.assertEqual(result["rmse_m"], 5.)
        self.assertEqual(result["terrain_count"], 2)
        self.assertEqual(result["sample_count"], 6)
        self.assertIn("not pooled", result["aggregation"])

    def test_bad_metric_values_rejected(self):
        for value in (np.nan, np.inf, -1):
            with self.assertRaises(ValueError):
                aggregate_by_terrain([{"terrain_id": "a", "rmse_m": value}])


class EvaluationContractTests(unittest.TestCase):
    def test_balanced_selection_visits_geometry_before_more_views(self):
        rows = [{"terrain_id": "a"}]*3+[{"terrain_id": "b"}]*2+[{"terrain_id": "c"}]
        self.assertEqual(balanced_indices(rows, 4), [0, 3, 5, 1])

    def _report(self, family="ddpm", steps=20, split="val"):
        return {"family": family, "profile": "pilot", "checkpoint": family+".pt",
                "request": {"data_fingerprint": "data", "split": split, "sample_ids": ["a", "b"],
                            "seeds": [1], "sampling_steps": steps, "guidance_scale": 1.},
                "metrics": {"rmse_m": 3. if family == "unet" else 2.}}

    def test_defaults_resolved_and_regression_has_one_pass(self):
        config = {"family": "ddpm", "diffusion": {"sampling_steps": 25, "guidance_scale": 1.5,
                                                     "cond_dropout": .1, "timesteps": 1000}}
        self.assertEqual(resolve_sampling_request(config), (25, 1.5))
        self.assertEqual(resolve_sampling_request({**config, "family": "unet"}), (1, 1.))
        with self.assertRaises(ValueError):
            resolve_sampling_request(config, sampling_steps=True)

    def test_regressor_can_be_ranked_but_diffusion_budgets_must_match(self):
        rows = compare_experiments([self._report("unet", 1), self._report("ddpm", 20), self._report("ldm", 20)])
        self.assertEqual(len(rows), 3)
        with self.assertRaisesRegex(ValueError, "sampling_steps"):
            compare_experiments([self._report("ddpm", 20), self._report("ldm", 50)])
        with self.assertRaisesRegex(ValueError, "Resolved"):
            compare_experiments([self._report("ddpm", None), self._report("ldm", None)])

    def test_leaderboard_cannot_mix_split_or_selected_ids(self):
        with self.assertRaisesRegex(ValueError, "split"):
            compare_experiments([self._report(), self._report("ldm", split="test")])
        altered = self._report("ldm")
        altered["request"]["sample_ids"] = ["a", "other"]
        with self.assertRaisesRegex(ValueError, "sample_ids"):
            compare_experiments([self._report(), altered])


class CachedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        np.savez_compressed(self.root/"prediction_0000.npz", prediction_m=np.ones((4, 4)),
                            target_m=np.zeros((4, 4)), visible_mask=np.ones((4, 4), dtype=bool))
        with (self.root/"per_sample.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "terrain_id", "seed", "rmse_m"])
            writer.writeheader()
            writer.writerow({"sample_id": "one", "terrain_id": "terrain", "seed": 7, "rmse_m": 1.})
        self.report = {"request": {"sample_ids": ["one"], "seeds": [7]},
                       "previews": [{"sample_id": "one", "prediction_path": "prediction_0000.npz"}],
                       "files": {name: sha256_file(self.root/name) for name in ("prediction_0000.npz", "per_sample.csv")}}

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_receipt_accepted(self):
        self.assertEqual(verify_evaluation_cache(self.root, self.report), self.report)

    def test_finite_modified_npz_rejected(self):
        np.savez_compressed(self.root/"prediction_0000.npz", prediction_m=np.ones((4, 4))*100,
                            target_m=np.zeros((4, 4)), visible_mask=np.ones((4, 4), dtype=bool))
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_evaluation_cache(self.root, self.report)

    def test_csv_modification_rejected(self):
        with (self.root/"per_sample.csv").open("a") as handle:
            handle.write("other,terrain,7,1\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_evaluation_cache(self.root, self.report)

    def test_even_rehashed_csv_must_match_sample_ids(self):
        path = self.root/"per_sample.csv"
        path.write_text(path.read_text().replace("one,terrain", "other,terrain"))
        self.report["files"]["per_sample.csv"] = sha256_file(path)
        with self.assertRaisesRegex(ValueError, "identities"):
            verify_evaluation_cache(self.root, self.report)

    def test_changed_request_is_not_reused(self):
        with self.assertRaises(FileExistsError):
            verify_evaluation_cache(self.root, self.report, {"sample_ids": ["different"], "seeds": [7]})


if __name__ == "__main__":
    unittest.main()
