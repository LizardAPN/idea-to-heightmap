"""Run the real stage-09 data, validation and packaging path with a test predictor."""
import copy
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from heightmap_image.config import config_fingerprint
from heightmap_image.data import dataset_fingerprint, load_normalization, load_records, sha256_file
from heightmap_image.island_generalization import (
    ARMS, evaluate_island_generalization, plan_island_generalization,
    prepare_island_generalization, reference_island_generalization, train_island_generalization,
)


class Stage09IntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "src/heightmap_image").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text('[project]\nname = "smoke-fixture"\n', encoding="utf-8")

    def test_optimizer_budget_and_only_planned_treatments_differ(self):
        for profile in ("smoke", "pilot"):
            with self.subTest(profile=profile):
                plan = plan_island_generalization(self.root, profile=profile)
                spec = plan["request"]["data_spec"]
                self.assertEqual(list(plan["models"]), list(ARMS))
                self.assertNotIn("screenprint", spec["styles"])
                self.assertEqual("screenprint" in spec["challenge_styles"], profile == "pilot")
                common = []
                for name, model in plan["models"].items():
                    c = copy.deepcopy(model["config"])
                    self.assertEqual(c["data"].pop("appearance_policy"), "appearance_v1" if name == "mixed" else "illustration_v1")
                    self.assertEqual(c["encoder"].pop("feature_fusion", "last"), "multilevel" if name in {"joint", "fusion"} else "last")
                    self.assertEqual(c["training"].pop("water_weight", 0.), .1 if name in {"joint", "water"} else 0.)
                    if name in {"joint", "water"}:
                        self.assertEqual(c["training"].pop("water_temperature_m"), 8.)
                    self.assertEqual(Path(c.pop("output_dir")) / "checkpoints/last.pt", Path(model["checkpoint"]))
                    common.append(c)
                self.assertTrue(all(c == common[0] for c in common))
                self.assertEqual(len({m["config_fingerprint"] for m in plan["models"].values()}), len(ARMS))
                if profile == "pilot":
                    options = common[0]["training"]
                    self.assertEqual(options["epochs"] * options["limit_train_batches"] // options["grad_accumulation"], 9450)
                    self.assertEqual(spec["terrain_count"], 600)
                    self.assertEqual(spec["benchmark_terrain_count"], 50)

    def test_real_preparation_and_evaluation_with_stubbed_network(self):
        plan = plan_island_generalization(self.root, profile="smoke", terrain_count=6, benchmark_terrain_count=4)
        first = prepare_island_generalization(plan, render_workers=1)
        second = prepare_island_generalization(plan, render_workers=1)
        for key in first["datasets"]:
            self.assertEqual(first["datasets"][key]["fingerprint"], second["datasets"][key]["fingerprint"])
        self.assertEqual(first["benchmarks"], second["benchmarks"])
        data = Path(first["datasets"]["training"]["path"])
        coverage = first["terrain_coverage"]["crossed"]
        self.assertEqual((coverage["terrains"], coverage["images"]), (2, 16))
        train = load_records(data, "train")
        seen = set()
        heights = []
        for row in train:
            if row["terrain_id"] not in seen:
                seen.add(row["terrain_id"])
                with np.load(data / row["height_path"], allow_pickle=False) as sample:
                    heights.append(sample["height_m"][sample["valid_mask"].astype(bool)].astype(np.float64))
        values = np.concatenate(heights)
        norm = load_normalization(data)
        self.assertAlmostEqual(values.mean(), norm["mean_m"], places=5)
        self.assertAlmostEqual(values.std(), norm["std_m"], places=5)
        benchmark_ids = {row["terrain_id"] for row in load_records(first["datasets"]["challenge"]["path"], "val")}
        self.assertTrue(seen.isdisjoint(benchmark_ids))
        fingerprint = dataset_fingerprint(data)

        def fake_train(config, *, resume=False, restart_before_first_epoch=False):
            checkpoint = Path(config["output_dir"]) / "checkpoints/last.pt"
            self.assertFalse(resume)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(f"mock-network {checkpoint.parent.parent.name}".encode())
            return {"completed": True, "config_fingerprint": config_fingerprint(config), "data_fingerprint": fingerprint,
                    "last_checkpoint": str(checkpoint)}

        def load_stub(path, device, **options):
            name = Path(path).parent.parent.name
            return {"config": plan["models"][name]["config"], "device": SimpleNamespace(type="cpu"),
                    "checkpoint_sha256": sha256_file(path), "checkpoint": {"data_fingerprint": fingerprint},
                    "normalization": norm}

        training = SimpleNamespace(train_experiment=Mock(side_effect=fake_train))
        inference = SimpleNamespace(load_inference=load_stub, sample_heightmaps=Mock(
            return_value=np.zeros((1, 32, 32), dtype=np.float32)))
        with patch.dict(sys.modules, {"heightmap_image.training": training, "heightmap_image.inference": inference}):
            receipt = train_island_generalization(plan)
            evaluation = evaluate_island_generalization(plan, save_predictions=1)
            self.assertEqual(evaluation, evaluate_island_generalization(plan, save_predictions=1))
            refs = reference_island_generalization(plan)
        self.assertEqual(training.train_experiment.call_count, 5)
        self.assertEqual(inference.sample_heightmaps.call_count, 80)
        self.assertEqual(receipt["status"], "training_complete")
        self.assertFalse(evaluation["test_evaluated"])
        self.assertFalse(evaluation["active_selection_changed"])
        self.assertFalse(refs["previews"])
        summary = evaluation["summary"]
        self.assertEqual({r["candidate"] for r in summary["rows"]}, set(ARMS))
        for row in summary["camera_pairs"]:
            self.assertEqual(row["pair_count"], 8)
            self.assertEqual(row["terrain_count"], 2)
            self.assertEqual(row["mean_absolute_drift"], 0.)
        self.assertTrue(any(row["contrast"] == "fusion_water_interaction" and row["metric"] == "rmse_m" and
                            row["delta"] == 0 for row in summary["paired"]))
        self.assertTrue(any(row["field"] == "style_id" and row["value"] == "natural" for row in summary["breakdown"]))

        collect = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/collect_run_report.py"))["collect"]
        bundle = collect(self.root, Path("report.zip"), island_generalization=True, include_visuals=True)
        with zipfile.ZipFile(bundle["archive"]) as archive:
            self.assertIsNone(archive.testzip())
            files = archive.namelist()
            self.assertTrue(all(not name.endswith(".pt") for name in files))
            self.assertEqual(sum(name.endswith("per_sample.csv") for name in files), len(ARMS))
            self.assertEqual(sum(name.endswith("prediction_0000.npz") for name in files), len(ARMS))
            self.assertEqual(json.loads(archive.read("run_report.json"))["scope"], "island_generalization")

    def test_redirected_checkpoint_aborts_before_rendering(self):
        plan = plan_island_generalization(self.root, profile="smoke")
        plan["models"]["water"]["checkpoint"] = plan["models"]["mixed"]["checkpoint"]
        with self.assertRaisesRegex(ValueError, "Model plan"):
            prepare_island_generalization(plan, render_workers=1)
        self.assertFalse(Path(plan["study_dir"]).exists())
