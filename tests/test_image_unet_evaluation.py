"""UNet accuracy diagnostics: real CSV/metric/cache logic, mocked inference only."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from heightmap_image.data import sha256_file
from heightmap_image.domain_eval import evaluate_style_domain
from heightmap_image.metrics import aggregate_by_terrain
from heightmap_image.unet_evaluation import (
    METRICS, balanced_diagnostic_ids, evaluate_unet_controls, summarize_unet_evaluation,
)


def grid(terrains=22, views=8, styles=("natural", "toon", "clay")):
    return [{"sample_id": f"t{terrain:03d}_v{view}_{style}", "terrain_id": f"t{terrain:03d}",
             "view_id": view, "style_id": style}
            for terrain in range(terrains) for view in range(views) for style in styles]


class BalancedDiagnosticSelectionTests(unittest.TestCase):
    def test_48_cases_cover_terrain_camera_and_style_and_ignore_input_order(self):
        rows = grid()
        chosen = balanced_diagnostic_ids(rows, 48, 101)
        lookup = {row["sample_id"]: row for row in rows}
        actual = [lookup[sid] for sid in chosen]
        self.assertEqual(len(set(chosen)), 48)
        self.assertEqual({row["view_id"] for row in actual}, set(range(8)))
        self.assertEqual({row["style_id"] for row in actual}, {"natural", "toon", "clay"})
        counts = Counter(row["terrain_id"] for row in actual)
        self.assertEqual(len(counts), 22)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(chosen, balanced_diagnostic_ids(rows[::-1], 48, 101))
        self.assertEqual(chosen, balanced_diagnostic_ids(rows, 48, 101))
        self.assertNotEqual(chosen, balanced_diagnostic_ids(rows, 48, 102))

    def test_sparse_or_large_budget_returns_real_cases_only(self):
        rows = grid(3, 2)[::3]
        for cap in (1000, None):
            chosen = balanced_diagnostic_ids(rows, cap)
            self.assertEqual(set(chosen), {row["sample_id"] for row in rows})
            self.assertEqual(len(chosen), len(rows))
        self.assertEqual(balanced_diagnostic_ids([], 48), [])
        for cap in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                balanced_diagnostic_ids(rows, cap)
        with self.assertRaises(ValueError):
            balanced_diagnostic_ids(rows + [rows[0]], 48)
        with self.assertRaises(ValueError):
            balanced_diagnostic_ids(rows, 48, seed=-1)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Terrain a has two images; b has one. Macro RMSE is (2 + 9)/2 = 5.5.
        self.rows = []
        for sid, terrain, view, style, error in (("a0", "a", "0", "natural", 1.),
                                                ("a1", "a", "1", "toon", 3.),
                                                ("b0", "b", "0", "natural", 9.)):
            self.rows.append({"sample_id": sid, "terrain_id": terrain, "view_id": view,
                              "style_id": style, "seed": 101,
                              **{metric: error if metric != "hidden_rmse_m" else None for metric in METRICS}})
        with (self.root / "per_sample.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(self.rows)
        self.report = {"family": "unet", "split": "val", "output_dir": str(self.root),
                       "request": {"sample_ids": [row["sample_id"] for row in self.rows], "seeds": [101]},
                       "files": {"per_sample.csv": sha256_file(self.root / "per_sample.csv")},
                       "metrics": aggregate_by_terrain(self.rows)}

    def test_equal_terrain_summary_and_group_coverage(self):
        result = summarize_unet_evaluation(self.report)
        self.assertEqual(result["metrics"]["rmse_m"], 5.5)
        self.assertIsNone(result["metrics"]["hidden_rmse_m"])
        self.assertEqual(result["by_view"]["0"]["rmse_m"], 5.)
        self.assertEqual(result["by_style"]["toon"]["rmse_m"], 3.)
        self.assertEqual(result["coverage"]["sample_count"], 3)
        self.assertEqual(result["coverage"]["prediction_count"], 3)
        self.assertEqual(result["coverage"]["view_ids"], ["0", "1"])

    def test_changed_aggregate_or_request_is_not_trusted(self):
        altered = copy.deepcopy(self.report)
        altered["metrics"]["rmse_m"] = 0.
        with self.assertRaisesRegex(ValueError, "aggregate"):
            summarize_unet_evaluation(altered)
        altered = copy.deepcopy(self.report)
        altered["request"]["sample_ids"][0] = "another_case"
        with self.assertRaisesRegex(ValueError, "identities"):
            summarize_unet_evaluation(altered)
        altered = copy.deepcopy(self.report)
        altered["family"] = "ddpm"
        with self.assertRaises(ValueError):
            summarize_unet_evaluation(altered)

    def test_modified_csv_is_rejected_before_summarizing(self):
        with (self.root / "per_sample.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            summarize_unet_evaluation(self.report)

    def test_multiple_seeds_do_not_inflate_rgb_coverage(self):
        rows = [{**row, "seed": seed} for row in self.rows for seed in (101, 202)]
        with (self.root / "per_sample.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
        self.report["request"]["seeds"] = [101, 202]
        self.report["files"]["per_sample.csv"] = sha256_file(self.root / "per_sample.csv")
        self.report["metrics"] = aggregate_by_terrain(rows)
        result = summarize_unet_evaluation(self.report)
        self.assertEqual(result["coverage"]["sample_count"], 3)
        self.assertEqual(result["coverage"]["prediction_count"], 6)
        self.assertEqual(result["coverage"]["sample_counts_by_view"], {"0": 2, "1": 1})
        self.assertEqual(result["metrics"]["rmse_m"], 5.5)


class MockedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "fixture.pt"
        self.checkpoint.write_bytes(b"Not model weights: inference is explicitly mocked.")
        self.rows = grid(3, 2, ("natural", "clay"))
        self.norm = {"method": "train_global_zscore", "split": "train", "mean_m": 1., "std_m": 3.}
        self.session = {"config": {"family": "unet", "profile": "pilot", "data": {"image_size": 8, "height_size": 8}},
                        "checkpoint": {"data_fingerprint": "d" * 64}, "normalization": dict(self.norm),
                        "checkpoint_sha256": sha256_file(self.checkpoint)}

    def sample(self, root, row, **kwargs):
        value = 2. + 2. * int(row["terrain_id"][1:]) + .1 * int(row["view_id"])
        image = np.full((3, 8, 8), value / 10, dtype=np.float32)
        visible = np.zeros((1, 8, 8), dtype=bool); visible[:, :4] = True
        return {"image": image, "rgb": np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8),
                "height_m": np.full((1, 8, 8), value, dtype=np.float32),
                "valid_mask": np.ones((1, 8, 8), dtype=bool), "visible_mask": visible,
                "extent_m": np.float32(64.), "sample_id": row["sample_id"]}

    @staticmethod
    def predict(session, image, extent, **kwargs):
        return np.full((1, 8, 8), round(float(image[0, 0, 0]) * 10, 5), dtype=np.float32)

    @contextmanager
    def inference(self, module):
        api = ModuleType("heightmap_image.inference")
        api.load_inference = Mock(return_value=self.session)
        api.sample_heightmaps = Mock(side_effect=self.predict)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"heightmap_image.inference": api}))
            stack.enter_context(patch(module + ".dataset_fingerprint", return_value="d" * 64))
            stack.enter_context(patch(module + ".ImageTerrainDataset", return_value=SimpleNamespace(rows=self.rows, shape=(8, 8))))
            stack.enter_context(patch(module + ".load_numpy_sample", side_effect=self.sample))
            if module.endswith("unet_evaluation"):
                stack.enter_context(patch(module + ".load_normalization", return_value=self.norm))
            yield api

    def controls(self, **kwargs):
        return evaluate_unet_controls(self.checkpoint, self.root, sample_ids=[row["sample_id"] for row in self.rows[:4]],
                                      output_dir=self.root / "controls", **kwargs)

    def test_controls_measure_accuracy_and_use_other_terrain_same_view_style(self):
        with self.inference("heightmap_image.unet_evaluation") as api:
            report = self.controls()
            self.assertEqual(api.sample_heightmaps.call_count, 8)
            for call in api.sample_heightmaps.call_args_list:
                self.assertEqual(call.args[2], 64.)
                self.assertNotIn("geometry", call.kwargs)
            self.assertAlmostEqual(report["metrics"]["correct"]["rmse_m"], 0., places=6)
            self.assertGreater(report["metrics"]["mismatched"]["rmse_m"], 1.)
            self.assertGreater(report["metrics"]["constant"]["rmse_m"], .9)
            self.assertEqual(report["request"]["constant_train_mean_m"], 1.)
            with (self.root / "controls/per_sample.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                self.assertNotEqual(row["terrain_id"], row["mismatched_terrain_id"])
                self.assertEqual(row["view_id"], row["mismatched_view_id"])
                self.assertEqual(row["style_id"], row["mismatched_style_id"])
            self.assertNotIn("passed", report)

    def test_cache_reuses_metrics_and_rejects_corruption_or_changed_seed(self):
        with self.inference("heightmap_image.unet_evaluation") as api:
            first = self.controls()
            api.sample_heightmaps.reset_mock()
            again = self.controls()
            api.sample_heightmaps.assert_not_called()
            self.assertEqual(first["metrics"], again["metrics"])
            with self.assertRaises(FileExistsError):
                self.controls(seed=102)
            with (self.root / "controls/per_sample.csv").open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.controls()

    def test_unknown_case_non_unet_and_wrong_normalization_fail(self):
        with self.inference("heightmap_image.unet_evaluation"):
            for ids in (["missing"], [self.rows[0]["sample_id"]] * 2):
                with self.assertRaises(ValueError):
                    evaluate_unet_controls(self.checkpoint, self.root, sample_ids=ids, output_dir=self.root / "invalid")
            self.assertFalse((self.root / "invalid").exists())
            self.session["normalization"]["mean_m"] = 2.
            with self.assertRaisesRegex(ValueError, "normalization"):
                self.controls()
            self.session["config"]["family"] = "ddpm"
            with self.assertRaisesRegex(ValueError, "UNet-only"):
                self.controls()

    def test_domain_ids_override_cap_and_zero_previews_keep_all_metrics(self):
        ids = [row["sample_id"] for row in self.rows[:4]]
        with self.inference("heightmap_image.domain_eval") as api:
            report = evaluate_style_domain(self.checkpoint, self.root, split="val", style="grayscale",
                sample_ids=ids, max_samples=1, save_previews=0, output_dir=self.root / "domain")
            self.assertEqual(report["request"]["sample_ids"], ids)
            self.assertEqual(report["baseline_metrics"]["sample_count"], 4)
            self.assertEqual(report["previews"], [])
            self.assertEqual(set(report["files"]), {"per_sample.csv"})
            self.assertEqual(api.sample_heightmaps.call_count, 8)
            api.sample_heightmaps.reset_mock()
            evaluate_style_domain(self.checkpoint, self.root, split="val", style="grayscale",
                sample_ids=ids, max_samples=1, save_previews=0, output_dir=self.root / "domain")
            api.sample_heightmaps.assert_not_called()
            with self.assertRaises(FileExistsError):
                evaluate_style_domain(self.checkpoint, self.root, split="val", style="grayscale",
                    sample_ids=ids, save_previews=1, output_dir=self.root / "domain")

    def test_domain_preview_limit_and_legacy_default(self):
        ids = [row["sample_id"] for row in self.rows[:3]]
        def figure(path, *args):
            Path(path).write_bytes(b"comparison renderer mocked for this bounded-output test")
        with self.inference("heightmap_image.domain_eval"), patch("heightmap_image.domain_eval._save_comparison", side_effect=figure):
            for cap, expected, dirname in ((1, 1, "bounded"), (None, 3, "legacy")):
                report = evaluate_style_domain(self.checkpoint, self.root, split="val", sample_ids=ids,
                    save_previews=cap, output_dir=self.root / dirname)
                self.assertEqual(len(report["previews"]), expected)
                self.assertEqual(report["baseline_metrics"]["sample_count"], 3)
                self.assertEqual(len(list((self.root / dirname).glob("*.npz"))), expected)
                self.assertEqual("save_previews" in report["request"], cap is not None)
            with self.assertRaises(ValueError):
                evaluate_style_domain(self.checkpoint, self.root, sample_ids=["missing"], save_previews=0)
            with self.assertRaises(ValueError):
                evaluate_style_domain(self.checkpoint, self.root, save_previews=-1)


if __name__ == "__main__":
    unittest.main()
