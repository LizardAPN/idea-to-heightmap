"""Study integration on real data, with explicitly mocked training/inference.

These checks exercise planning, corpus generation, resolution derivation,
frozen evaluation, receipt/cache integrity and workflow isolation. They do not
claim to train useful weights. A separate gated test runs real Torch wiring.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from heightmap_image.config import config_fingerprint, experiment_config, load_config, save_config
from heightmap_image.data import dataset_fingerprint, load_normalization, load_records, sha256_file
from heightmap_image.geometry_detail_study import (
    describe_geometry_detail_study, evaluate_geometry_detail_study, geometry_detail_checkpoints,
    plan_geometry_detail_study, prepare_geometry_detail_study, preflight_geometry_detail_study,
    train_geometry_detail_study,
)


def project(root):
    (root / "src/heightmap_image").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname="geometry-detail-fixture"\n', encoding="utf-8")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class GeometryDetailStudyIntegrationTests(unittest.TestCase):
    options = dict(profile="smoke", terrain_count=6, benchmark_terrain_count=6, views=1,
                   image_size=64, epochs=1, seed=42, device="cpu",
                   include_previous_baseline=False, include_legacy_validation=False)

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.template = Path(cls.temporary.name) / "template"
        project(cls.template)
        plan = plan_geometry_detail_study(cls.template, **cls.options)
        with redirect_stdout(io.StringIO()):
            prepared = prepare_geometry_detail_study(plan)
        if prepared["status"] != "data_ready":
            raise AssertionError("Real small dataset preparation failed")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        # Every test receives independent bytes; corruption checks cannot alter
        # another test. Runtime-only locators are relocated without changing
        # any manifest, normalization or numerical artifact bytes.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project"
        shutil.copytree(self.template, self.root)
        for path in self.root.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            if str(self.template) in text:
                path.write_text(text.replace(str(self.template), str(self.root)), encoding="utf-8")
        self.plan = plan_geometry_detail_study(self.root, **self.options)
        self.data_path = Path(self.plan["study_dir"]) / "data.json"
        self.prepared = json.loads(self.data_path.read_text(encoding="utf-8"))

    def fake_train(self, config, *, resume=False, **kwargs):
        """Explicit mock: emit contracts, never produce model weights."""
        output = Path(config["output_dir"])
        (output / "checkpoints").mkdir(parents=True, exist_ok=True)
        fingerprint = dataset_fingerprint(config["data"]["root"])
        identity = config_fingerprint(config)
        payload = ("MOCKED TRAINING ONLY:" + identity + fingerprint).encode()
        for name in ("best.pt", "last.pt"):
            checkpoint = output / "checkpoints" / name
            if not checkpoint.exists():
                checkpoint.write_bytes(payload)
        save_config(config, output / "config.yaml")
        result = {"completed": True, "phase": "train", "epoch": config["training"]["epochs"],
                  "data_fingerprint": fingerprint, "config_fingerprint": identity,
                  "note": "Mocked training contracts; not model-quality evidence."}
        write_json(output / "result.json", result)
        return result

    @contextmanager
    def mocked_runtime(self, trainer=None):
        training = ModuleType("heightmap_image.training")
        training.train_experiment = Mock(side_effect=trainer or self.fake_train)
        inference = ModuleType("heightmap_image.inference")

        def session(checkpoint, device="auto"):
            checkpoint = Path(checkpoint)
            config = load_config(checkpoint.parent.parent / "config.yaml")
            return {"config": config, "checkpoint_path": str(checkpoint),
                    "checkpoint_sha256": sha256_file(checkpoint), "device": SimpleNamespace(type="cpu"),
                    "checkpoint": {"data_fingerprint": dataset_fingerprint(config["data"]["root"])},
                    "normalization": load_normalization(config["data"]["root"])}

        def predict(session, image, extent, **kwargs):
            size = session["config"]["data"]["height_size"]
            # A deliberately simple, visibly artificial response with metre units.
            return np.full((1, size, size), float(image.mean()) * 10.0, dtype=np.float32)

        inference.load_inference = Mock(side_effect=session)
        inference.sample_heightmaps = Mock(side_effect=predict)
        with patch.dict(sys.modules, {"heightmap_image.training": training, "heightmap_image.inference": inference}):
            yield training, inference

    def train(self, plan=None):
        with redirect_stdout(io.StringIO()):
            return train_geometry_detail_study(plan or self.plan)

    def evaluate(self, plan=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            return evaluate_geometry_detail_study(plan or self.plan, save_predictions=1, **kwargs)

    def test_plan_is_read_only_and_native_detail_matrix_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project(root)
            plan = plan_geometry_detail_study(root, **self.options)
            self.assertFalse((root / "runs").exists())
            rows = describe_geometry_detail_study(plan)
            self.assertEqual([row["height_size"] for row in rows], [16, 16, 32, 32, 64])
            self.assertEqual([row["token_grid"] for row in rows], [4, 4, 4, 8, 8])
            self.assertTrue(all(row["consistency"] == 0 for row in rows))
            self.assertTrue(all(row["epochs"] == 1 for row in rows))
            self.assertNotEqual(plan["request"]["data_spec"]["data_seed"], plan["request"]["data_spec"]["benchmark_seed"])
            ready = preflight_geometry_detail_study(plan, require_training=False)
            self.assertFalse(ready["training_runtime_checked"])
            self.assertEqual(ready["status"], "ready")
            self.assertFalse((root / "runs").exists())
        altered = copy.deepcopy(self.plan)
        altered["recipes"]["geometry_master"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "recipe"):
            preflight_geometry_detail_study(altered, require_training=False)
        changed = plan_geometry_detail_study(self.root, **{**self.options, "epochs": 2})
        self.assertNotEqual(changed["study_id"], self.plan["study_id"])
        self.assertEqual(changed["data_id"], self.plan["data_id"])
        with self.assertRaises(ValueError):
            plan_geometry_detail_study(self.root, **{**self.options, "data_seed": 2042, "benchmark_seed": 2042})

    def test_real_data_and_complete_pipeline_reuse_do_not_activate_a_model(self):
        fingerprint_before = {name: item["fingerprint"] for name, item in self.prepared["datasets"].items()}
        with redirect_stdout(io.StringIO()):
            reused = prepare_geometry_detail_study(self.plan)
        self.assertEqual(fingerprint_before, {name: item["fingerprint"] for name, item in reused["datasets"].items()})
        benchmark = reused["benchmarks"]["new_geometry"]
        self.assertEqual(benchmark["terrain_count"], 4)
        self.assertEqual(benchmark["sample_count"], 8)
        # High/low targets share actual RGB/camera bytes and held-out identities.
        master = load_records(reused["datasets"]["geometry_master"]["path"])
        for name in ("geometry_h16", "geometry_h32"):
            derived = load_records(reused["datasets"][name]["path"])
            self.assertEqual([(r["sample_id"], r["rgb_sha256"], r["camera"]) for r in master],
                             [(r["sample_id"], r["rgb_sha256"], r["camera"]) for r in derived])
        with self.mocked_runtime() as (training, inference):
            trained = self.train()
            self.assertEqual(trained["status"], "training_complete")
            checkpoints = geometry_detail_checkpoints(self.plan)
            self.assertEqual(set(checkpoints), set(self.plan["models"]))
            evaluated = self.evaluate()
            self.assertEqual(evaluated["status"], "complete")
            suite = evaluated["suites"]["new_geometry"]
            self.assertEqual(len(suite["comparison"]["rows"]), len(self.plan["models"]))
            self.assertEqual(len(inference.sample_heightmaps.call_args_list), 8 * len(self.plan["models"]))
            common_ids = [report["request"]["benchmark_request"]["sample_ids"] for report in suite["reports"].values()]
            self.assertTrue(all(ids == common_ids[0] for ids in common_ids))
            hashes_before = {name: row["checkpoint_sha256"] for name, row in checkpoints.items()}
            self.train()
            self.assertTrue(all(call.kwargs["resume"] for call in training.train_experiment.call_args_list[-len(self.plan["models"]):]))
            inference.sample_heightmaps.reset_mock()
            again = self.evaluate()
            inference.sample_heightmaps.assert_not_called()
            self.assertEqual(again["status"], "complete")
            self.assertEqual(hashes_before, {name: row["checkpoint_sha256"] for name, row in geometry_detail_checkpoints(self.plan).items()})
        self.assertFalse(evaluated["test_evaluated"])
        self.assertFalse(evaluated["active_selection_changed"])
        self.assertFalse((self.root / "runs/image_workflow.json").exists())

    def test_empty_changed_or_reduced_benchmark_suites_are_rejected(self):
        for change in ("empty", "source", "subset"):
            altered = copy.deepcopy(self.prepared)
            if change == "empty":
                altered["benchmarks"] = {}
            elif change == "source":
                altered["benchmarks"]["new_geometry"]["source_dataset_dir"] = altered["datasets"]["geometry_master"]["path"]
            else:
                altered["benchmarks"]["new_geometry"]["request"]["sample_ids"].pop()
            write_json(self.data_path, altered)
            with self.mocked_runtime() as (training, _):
                with self.assertRaises(ValueError):
                    self.train()
                training.train_experiment.assert_not_called()
        write_json(self.data_path, self.prepared)

    def test_prepared_receipt_identity_is_checked(self):
        for field, changed in (("study_id", "another-study"), ("schema_version", 999)):
            altered = copy.deepcopy(self.prepared)
            altered[field] = changed
            write_json(self.data_path, altered)
            with self.mocked_runtime() as (training, _):
                with self.assertRaises(ValueError):
                    self.train()
                training.train_experiment.assert_not_called()
        write_json(self.data_path, self.prepared)

    def test_changed_dataset_fingerprint_or_native_recipe_is_rejected(self):
        dataset = Path(self.prepared["datasets"]["geometry_master"]["path"])
        metadata_path = dataset / "dataset.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["generation_config"]["seed"] += 1
        write_json(metadata_path, metadata)
        with self.mocked_runtime() as (training, _):
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.train()
            training.train_experiment.assert_not_called()
        # Merely updating data.json's fingerprint must not adopt an alien recipe.
        updated = copy.deepcopy(self.prepared)
        updated["datasets"]["geometry_master"]["fingerprint"] = dataset_fingerprint(dataset)
        write_json(self.data_path, updated)
        with self.mocked_runtime() as (training, _):
            with self.assertRaisesRegex(ValueError, "recipe"):
                self.train()
            training.train_experiment.assert_not_called()

    def test_interrupted_training_keeps_partial_state_and_resumes_existing_arms(self):
        calls = []
        def interrupted(config, **kwargs):
            calls.append(Path(config["output_dir"]).name)
            if len(calls) == 3:
                raise RuntimeError("Explicit simulated interruption")
            return self.fake_train(config, **kwargs)
        with self.mocked_runtime(trainer=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.train()
        path = Path(self.plan["study_dir"]) / "study.json"
        partial = json.loads(path.read_text())
        self.assertEqual(partial["status"], "training")
        self.assertEqual(len(partial["models"]), 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            geometry_detail_checkpoints(self.plan)
        original_hashes = {name: row["checkpoint_sha256"] for name, row in partial["models"].items()}
        with self.mocked_runtime() as (training, _):
            finished = self.train()
        self.assertEqual(finished["status"], "training_complete")
        self.assertEqual([call.kwargs["resume"] for call in training.train_experiment.call_args_list[:3]], [True, True, False])
        for name, checksum in original_hashes.items():
            self.assertEqual(finished["models"][name]["checkpoint_sha256"], checksum)

    def test_modified_checkpoint_and_failed_evaluation_cannot_report_success(self):
        with self.mocked_runtime():
            self.train()
            evaluated = self.evaluate()
            first = next(iter(evaluated["suites"]["new_geometry"]["reports"].values()))
            with (Path(first["output_dir"]) / "per_sample.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.evaluate()
        status = json.loads((Path(evaluated["output_dir"]) / "evaluation.json").read_text())
        self.assertNotEqual(status["status"], "complete")
        first_model = next(iter(self.plan["models"].values()))
        Path(first_model["checkpoint"]).write_bytes(b"MODIFIED MOCK CHECKPOINT")
        with self.assertRaisesRegex(ValueError, "Checkpoint bytes changed"):
            geometry_detail_checkpoints(self.plan)

    def test_historical_reference_and_original_validation_preserve_workflow(self):
        dataset = self.prepared["datasets"]["legacy_master"]["path"]
        output = self.root / "runs/historical/unet_seed42"
        config = experiment_config("unet", "smoke", dataset_dir=dataset, output_dir=str(output), seed=42)
        config["data"].update(image_size=32, height_size=64)
        self.fake_train(config)
        checkpoint = output / "checkpoints/best.pt"
        workflow_path = self.root / "runs/image_workflow.json"
        workflow = {"schema_version": 2, "project_root": str(self.root), "profile": "smoke",
                    "dataset_dir": dataset, "dataset_fingerprint": dataset_fingerprint(dataset),
                    "checkpoint_sets": {"baseline": {"unet_seed42": str(checkpoint)}},
                    "active_run_name": "baseline", "selection": {"checkpoint": str(checkpoint), "note": "preserve exactly"}}
        write_json(workflow_path, workflow)
        before = workflow_path.read_bytes()
        options = {**self.options, "include_previous_baseline": True, "include_legacy_validation": True}
        plan = plan_geometry_detail_study(self.root, **options)
        with redirect_stdout(io.StringIO()):
            prepared = prepare_geometry_detail_study(plan)
        self.assertEqual(set(prepared["benchmarks"]), {"new_geometry", "legacy_regression"})
        with self.mocked_runtime():
            self.train(plan)
            result = self.evaluate(plan)
        self.assertEqual(result["candidate_roles"]["previous_baseline"], "historical_reference_not_equal_budget_ablation")
        self.assertEqual(set(result["suites"]), {"new_geometry", "legacy_regression"})
        self.assertEqual(workflow_path.read_bytes(), before)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Install the declared Torch extra for real study training/inference")
class RealGeometryDetailStudyTests(unittest.TestCase):
    def test_real_small_study_runs_from_plan_to_frozen_metrics(self):
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project(root)
            plan = plan_geometry_detail_study(root, profile="smoke", variants=("geometry", "detail"),
                       terrain_count=6, benchmark_terrain_count=4, views=1, image_size=32,
                       epochs=1, device="cpu", include_previous_baseline=False, include_legacy_validation=False)
            with redirect_stdout(io.StringIO()):
                prepare_geometry_detail_study(plan)
                trained = train_geometry_detail_study(plan)
                evaluated = evaluate_geometry_detail_study(plan, device="cpu", save_predictions=1)
            self.assertEqual(trained["status"], "training_complete")
            self.assertEqual(evaluated["status"], "complete")
            self.assertFalse(evaluated["active_selection_changed"])
            rows = evaluated["suites"]["new_geometry"]["comparison"]["rows"]
            self.assertEqual({row["native_height_size"] for row in rows}, {16, 32})
            self.assertTrue(all(np.isfinite(row["rmse_m"]) for row in rows))


if __name__ == "__main__":
    unittest.main()
