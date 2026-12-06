"""Real frozen-data, physical-metric and cache checks; inference alone is mocked."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from heightmap_image.data import dataset_fingerprint, load_normalization, load_records, load_numpy_sample, sha256_file
from heightmap_image.geometry_benchmark import (
    _assert_no_training_overlap, compare_geometry_benchmarks, create_geometry_benchmark,
    evaluate_geometry_benchmark, resample_prediction, verify_geometry_evaluation,
)
from heightmap_image.metrics import height_metrics
from heightmap_image.synthetic import generate_dataset


class NodeCentredResamplingTests(unittest.TestCase):
    def test_planes_keep_their_world_endpoints_and_physical_slopes(self):
        extent = 1024.0
        for source_size, target_size in ((16, 64), (64, 128), (128, 256), (256, 64)):
            z, x = np.meshgrid(np.linspace(0, extent, source_size), np.linspace(0, extent, source_size), indexing="ij")
            source = 19.5 + 0.17 * x - 0.11 * z
            zt, xt = np.meshgrid(np.linspace(0, extent, target_size), np.linspace(0, extent, target_size), indexing="ij")
            expected = 19.5 + 0.17 * xt - 0.11 * zt
            result = resample_prediction(source, target_size)
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(result[np.ix_([0, -1], [0, -1])], source[np.ix_([0, -1], [0, -1])])
            self.assertLess(height_metrics(result, expected, np.ones_like(expected, bool), extent_m=extent)["rmse_m"], 1e-10)

    def test_invalid_values_and_dimensions_are_rejected(self):
        for source, size in ((np.zeros((1, 16)), 32), (np.full((16, 16), np.nan), 32),
                             (np.zeros((16, 16)), True), (np.zeros((16, 16)), 1)):
            with self.assertRaises(ValueError):
                resample_prediction(source, size)


class FrozenGeometryBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.train_dir = cls.root / "train_corpus"
        cls.benchmark_dir = cls.root / "benchmark_corpus"
        generate_dataset(cls.train_dir, terrain_count=9, height_size=16, image_size=32,
                         views=2, styles=("natural", "clay"), seed=303)
        generate_dataset(cls.benchmark_dir, terrain_count=9, height_size=32, image_size=32,
                         views=2, styles=("natural", "clay"), seed=515)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(dir=self.root))
        self.checkpoint = self.case / "mock-checkpoint.pt"
        self.checkpoint.write_bytes(b"Explicitly mocked inference; not serialized model weights.")
        self.session = {"config": {"family": "unet", "profile": "smoke",
                                   "data": {"root": str(self.train_dir), "image_size": 32, "height_size": 16}},
                        "checkpoint": {"data_fingerprint": dataset_fingerprint(self.train_dir)},
                        "checkpoint_sha256": sha256_file(self.checkpoint),
                        "checkpoint_path": str(self.checkpoint), "device": SimpleNamespace(type="cpu"),
                        "normalization": load_normalization(self.train_dir)}

    @contextmanager
    def inference(self, value=3.25):
        api = ModuleType("heightmap_image.inference")
        api.load_inference = Mock(return_value=self.session)
        api.sample_heightmaps = Mock(return_value=np.full((1, 16, 16), value, dtype=np.float32))
        with patch.dict(sys.modules, {"heightmap_image.inference": api}):
            yield api

    def benchmark(self, **kwargs):
        return create_geometry_benchmark(self.benchmark_dir, self.case / "frozen", **kwargs)

    def evaluate(self, benchmark, **kwargs):
        return evaluate_geometry_benchmark(self.checkpoint, benchmark,
                                          training_dataset_dir=self.train_dir,
                                          output_dir=self.case / "evaluation", **kwargs)

    def test_topology_opt_in_measures_old_corpus_and_reuses_verified_cache(self):
        from heightmap_image.generalization_analysis import summarize_generalization
        frozen = self.benchmark(max_samples=2)
        with self.inference() as api:
            original = self.evaluate(frozen, water_topology=True, save_predictions=1, local_dino_repo="repo-A")
            cached = self.evaluate(frozen, water_topology=True, save_predictions=1, local_dino_repo="repo-B")
            self.assertEqual(api.sample_heightmaps.call_count, 2)
            self.assertEqual(api.load_inference.call_args.kwargs["local_dino_repo"], "repo-B")
        summary = summarize_generalization({"fixed": {"mixed": cached}}, bootstrap_replicates=10)
        self.assertEqual(original["request"]["water_topology"], "v1")
        self.assertEqual(summary["rows"][0]["land_fraction_pred"], 1.)
        self.assertEqual(summary["camera_pairs"][0]["pair_count"], 0)

    def test_benchmark_freezes_audited_records_and_rejects_rebinding(self):
        frozen = self.benchmark(max_samples=2)
        self.assertEqual(frozen["sample_count"], 2)
        self.assertEqual(frozen, self.benchmark(max_samples=2))
        self.assertTrue(all(row["split"] == "val" for row in map(json.loads,
                        (self.case / "frozen/samples.jsonl").read_text().splitlines())))
        with self.assertRaises(FileExistsError):
            self.benchmark(max_samples=3)
        with self.assertRaises(ValueError):
            self.benchmark(split="train")
        with self.assertRaises(ValueError):
            create_geometry_benchmark(self.benchmark_dir, self.case / "test", split="test")

    def test_common_grid_metrics_keep_metres_and_checkpoint_normalization(self):
        frozen = self.benchmark(max_samples=2)
        captured_norms = []
        def capture(root, row, **kwargs):
            captured_norms.append(kwargs["normalization"])
            return load_numpy_sample(root, row, **kwargs)
        with self.inference() as api, patch("heightmap_image.geometry_benchmark.load_numpy_sample", side_effect=capture):
            report = self.evaluate(frozen, candidate_name="coarse")
        self.assertEqual(api.sample_heightmaps.call_count, 2)
        self.assertEqual(captured_norms, [self.session["normalization"]] * 2)
        for call in api.sample_heightmaps.call_args_list:
            self.assertNotIn("geometry", call.kwargs)
            self.assertEqual(call.args[1].shape, (3, 32, 32))
        self.assertEqual(report["resolution"]["native_height_size"], 16)
        self.assertEqual(report["resolution"]["benchmark_height_size"], 32)
        self.assertFalse(report["resolution"]["adds_detail"])
        preview = report["previews"][0]
        with np.load(self.case / "evaluation" / preview["prediction_path"], allow_pickle=False) as arrays:
            np.testing.assert_allclose(arrays["prediction_m"], np.full((32, 32), 3.25), rtol=0, atol=1e-12)
            expected = height_metrics(arrays["prediction_m"], arrays["target_m"], arrays["valid_mask"],
                                      extent_m=float(arrays["extent_m"]), visible_mask=arrays["visible_mask"])
            self.assertGreater(expected["rmse_m"], 1)
        self.assertTrue(report["training_separation"]["passed"])

    def test_cached_evaluation_is_numerically_verified_and_not_rerun(self):
        frozen = self.benchmark(max_samples=2)
        with self.inference() as api:
            first = self.evaluate(frozen)
            api.sample_heightmaps.reset_mock()
            second = self.evaluate(self.case / "frozen/benchmark.json")
            api.sample_heightmaps.assert_not_called()
            self.assertEqual(first["metrics"], second["metrics"])
            with self.assertRaises(FileExistsError):
                self.evaluate(frozen, seed=102)
        corrupted = copy.deepcopy(first)
        corrupted["metrics"]["rmse_m"] = 0
        with self.assertRaisesRegex(ValueError, "aggregate"):
            verify_geometry_evaluation(corrupted)
        with (self.case / "evaluation/per_sample.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_geometry_evaluation(first)

    def test_modified_benchmark_manifest_is_rejected_before_inference(self):
        frozen = self.benchmark(max_samples=2)
        with (self.case / "frozen/samples.jsonl").open("a") as handle:
            handle.write("\n")
        with self.inference() as api:
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.evaluate(frozen)
            api.sample_heightmaps.assert_not_called()

    def test_training_fingerprint_normalization_and_family_cannot_be_bypassed(self):
        frozen = self.benchmark(max_samples=2)
        original = copy.deepcopy(self.session)
        for change, expected in (("fingerprint", "fingerprint"), ("normalization", "normalization"),
                                 ("family", "UNet only"), ("resolution", "grid")):
            self.session = copy.deepcopy(original)
            if change == "fingerprint":
                self.session["checkpoint"]["data_fingerprint"] = "a" * 64
            elif change == "normalization":
                self.session["normalization"]["mean_m"] += 1
            elif change == "family":
                self.session["config"]["family"] = "ddpm"
            else:
                self.session["config"]["data"]["height_size"] = 32
            with self.inference() as api:
                with self.assertRaisesRegex(ValueError, expected):
                    self.evaluate(frozen)
                api.sample_heightmaps.assert_not_called()

    def test_own_heldout_validation_is_allowed_but_training_geometry_is_not(self):
        frozen = create_geometry_benchmark(self.train_dir, self.case / "old_validation", name="legacy_regression", max_samples=2)
        with self.inference():
            report = self.evaluate(frozen)
        self.assertTrue(report["training_separation"]["passed"])
        train = load_records(self.train_dir, "train")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            _assert_no_training_overlap(self.train_dir, train, self.train_dir, [train[0]])
        renamed = copy.deepcopy(train[0])
        for key in ("sample_id", "terrain_id", "group_id", "rgb_sha256", "height_sha256"):
            renamed[key] = "renamed-" + renamed[key]
        renamed["source"] = {}
        with self.assertRaisesRegex(ValueError, "exact_rotation_invariant_geometry"):
            _assert_no_training_overlap(self.train_dir, train, self.train_dir, [renamed])

    def test_lineage_detects_cross_resolution_training_overlap(self):
        train = load_records(self.train_dir, "train")
        independent = copy.deepcopy(load_records(self.benchmark_dir, "val")[0])
        independent["source"] = copy.deepcopy(train[0]["source"])
        with self.assertRaisesRegex(ValueError, "source_provenance"):
            _assert_no_training_overlap(self.train_dir, train, self.benchmark_dir, [independent])

    def test_comparison_requires_same_physical_suite_and_never_ranks_test(self):
        frozen = self.benchmark(max_samples=2)
        with self.inference():
            first = self.evaluate(frozen)
            second = evaluate_geometry_benchmark(self.checkpoint, frozen, output_dir=self.case / "evaluation_two",
                                                  training_dataset_dir=self.train_dir, candidate_name="second")
        comparison = compare_geometry_benchmarks({"first": first, "second": second})
        self.assertEqual(comparison["ranking_by_val_rmse"], ["first", "second"])
        self.assertEqual(comparison["paired_differences"]["second"]["mean_delta_rmse_m"], 0)
        self.assertIsNone(comparison["automatic_selection"])
        other = create_geometry_benchmark(self.benchmark_dir, self.case / "other", max_samples=3)
        with self.inference():
            third = evaluate_geometry_benchmark(self.checkpoint, other, output_dir=self.case / "evaluation_three")
        with self.assertRaisesRegex(ValueError, "different frozen"):
            compare_geometry_benchmarks({"first": first, "third": third})
        test = create_geometry_benchmark(self.benchmark_dir, self.case / "test", split="test", allow_test=True)
        with self.inference():
            with self.assertRaisesRegex(ValueError, "allow_test"):
                evaluate_geometry_benchmark(self.checkpoint, test, output_dir=self.case / "test_evaluation")
            test_report = evaluate_geometry_benchmark(self.checkpoint, test, output_dir=self.case / "test_evaluation", allow_test=True)
        self.assertIsNone(compare_geometry_benchmarks([test_report])["ranking_by_val_rmse"])


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Install the declared Torch extra for real cross-resolution inference")
class RealGeometryBenchmarkIntegrationTests(unittest.TestCase):
    def test_two_real_checkpoints_with_distinct_training_grids_share_physical_truth(self):
        import torch
        from heightmap_image.config import experiment_config
        from heightmap_image.training import train_experiment
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            benchmark_data = root / "benchmark_data"
            generate_dataset(benchmark_data, terrain_count=6, height_size=32, image_size=32,
                             views=1, styles=("natural",), seed=919)
            benchmark = create_geometry_benchmark(benchmark_data, root / "benchmark")
            reports = {}
            for size in (16, 32):
                dataset = root / f"train{size}"
                generate_dataset(dataset, terrain_count=6, height_size=size, image_size=32,
                                 views=1, styles=("natural",), seed=717)
                config = experiment_config("unet", "smoke", dataset_dir=str(dataset), output_dir=str(root / f"run{size}"))
                config["data"].update(height_size=size, image_size=32)
                config["training"].update(device="cpu", epochs=1, limit_train_batches=1, limit_val_batches=1)
                trained = train_experiment(config)
                self.assertTrue(trained["completed"])
                reports[f"native{size}"] = evaluate_geometry_benchmark(
                    root / f"run{size}" / "checkpoints/best.pt", benchmark,
                    training_dataset_dir=dataset, output_dir=root / f"eval{size}", device="cpu", candidate_name=f"native{size}")
            compared = compare_geometry_benchmarks(reports)
            self.assertEqual({row["native_height_size"] for row in compared["rows"]}, {16, 32})
            for row in compared["rows"]:
                self.assertTrue(np.isfinite(row["rmse_m"]))
            self.assertIsNone(compared["automatic_selection"])


if __name__ == "__main__":
    unittest.main()
