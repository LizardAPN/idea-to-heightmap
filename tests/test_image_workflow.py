"""Notebook configuration edits must be explicit and must affect run identity."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from heightmap_image.config import apply_overrides, config_fingerprint, experiment_config
from heightmap_image.data import dataset_fingerprint
from heightmap_image.synthetic import generate_dataset
from heightmap_image.workflow import (
    find_project_root, get_checkpoints, load_plan, load_selection, load_workflow,
    save_plan, save_selection, save_workflow, workflow_status,
)


class NotebookOverrideTests(unittest.TestCase):
    def test_nested_edits_change_fingerprint_without_mutating_presets(self):
        original = experiment_config("dit", "pilot")
        snapshot = copy.deepcopy(original)
        edited = apply_overrides(original, {
            "training": {"learning_rate": 1e-4, "epochs": 30},
            "model": {"depth": 6},
        })
        self.assertEqual(original, snapshot)
        self.assertEqual(edited["model"]["depth"], 6)
        self.assertNotEqual(config_fingerprint(edited), config_fingerprint(original))

    def test_typos_and_workflow_identity_overrides_are_rejected(self):
        for edits in ({"training": {"learning_rage": 1e-4}}, {"family": "ldm"},
                      {"data": {"root": "somewhere"}}, {"seed": 7}, {"output_dir": "elsewhere"}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                apply_overrides(experiment_config(), edits)

    def test_invalid_edits_are_validated_immediately(self):
        with self.assertRaises(ValueError):
            apply_overrides(experiment_config(), {"training": {"batch_size": 0}})
        with self.assertRaises(ValueError):
            apply_overrides(experiment_config(profile="pilot"), {"data": {"image_size": 225}})

    def test_local_weight_path_is_an_explicit_optional_setting(self):
        config = apply_overrides(experiment_config(profile="pilot"), {
            "encoder": {"weights_path": "/cache/dinov2.pth", "allow_download": False},
        })
        self.assertEqual(config["encoder"]["weights_path"], "/cache/dinov2.pth")


class PortableWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.source = Path(cls.fixture.name) / "dataset"
        generate_dataset(cls.source, terrain_count=3, height_size=32, image_size=64,
                         views=1, styles=("natural", "clay"), seed=42, extent_m=128.)

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        (self.root / "src/heightmap_image").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text("[project]\nname='test-project'\n")
        self.data = self.root / "data/processed/demo"
        shutil.copytree(self.source, self.data)

    def plan(self, **updates):
        return save_plan(self.root, {"terrain_count": 3, "views": 1, "styles": ["natural", "clay"],
                                     "seed": 42, "extent_m": 128., **updates})

    def publish(self):
        return save_workflow(self.root, {
            "profile": "smoke", "source_mode": "procedural", "backend": "numpy",
            "dataset_dir": str(self.data), "dataset_fingerprint": dataset_fingerprint(self.data),
            "extent_m": 128., "dataset_tag": "v1",
        })

    def checkpoint(self, run="baseline", family="unet", content=b"fake checkpoint bytes"):
        path = self.root / "runs/image_smoke/data-id" / run / f"{family}_seed42/checkpoints/best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        state = load_workflow(self.root)
        sets = state.get("checkpoint_sets", {})
        sets.setdefault(run, {})[f"{family}_seed42"] = str(path)
        save_workflow(self.root, {"checkpoint_sets": sets, "active_run_name": run,
                                  "checkpoints": sets[run]})
        return path

    def test_root_is_found_from_arbitrarily_nested_notebook_directory(self):
        nested = self.root / "notebooks/rearranged/further"
        nested.mkdir(parents=True)
        self.assertEqual(find_project_root(nested), self.root)

    def test_plan_is_portable_and_runtime_editor_path_does_not_change_recipe(self):
        plan = self.plan(dem_config=self.root / "configs/kartverket.yaml")
        stored = json.loads((self.root / "runs/image_plan.json").read_text())
        self.assertEqual(stored["dem_config"], "configs/kartverket.yaml")
        self.assertTrue(Path(plan["dem_config"]).is_absolute())
        changed_runtime = self.plan(unity_editor=self.root / "tools/Unity")
        self.assertEqual(plan["plan_fingerprint"], changed_runtime["plan_fingerprint"])
        other = self.plan(dataset_tag="v2")
        self.assertNotEqual(plan["plan_fingerprint"], other["plan_fingerprint"])

    def test_new_plan_does_not_adopt_old_dataset_until_step_two_publishes_it(self):
        self.publish()  # Backward-compatible workflow without any plan.
        self.plan()
        with self.assertRaisesRegex(ValueError, "02_build_dataset"):
            load_workflow(self.root)
        self.publish()
        self.assertEqual(load_workflow(self.root)["plan_fingerprint"], load_plan(self.root)["plan_fingerprint"])

    def test_changed_plan_blocks_existing_artifacts_without_deleting_runs(self):
        self.plan(); self.publish()
        checkpoint = self.checkpoint()
        save_selection(self.root, checkpoint, evaluation_id="val-v1")
        self.plan(dataset_tag="next")
        self.assertTrue(checkpoint.is_file())
        with self.assertRaisesRegex(ValueError, "02_build_dataset"):
            load_selection(self.root)
        self.publish()  # Same bytes can be explicitly audited/re-published in 02.
        state = load_workflow(self.root)
        self.assertNotIn("checkpoint_sets", state)
        self.assertNotIn("selection", state)
        self.assertTrue(checkpoint.is_file())

    def test_incompatible_recipe_cannot_be_attached_to_new_plan(self):
        self.plan(terrain_count=4)
        with self.assertRaisesRegex(ValueError, "recipe"):
            self.publish()

    def test_repo_relocation_keeps_dataset_runs_and_selection_resolvable(self):
        self.plan(); self.publish()
        checkpoint = self.checkpoint(run="experiment_v1")
        saved = save_selection(self.root, checkpoint, evaluation_id="val-v1", sampling={"sampling_steps": 4, "guidance_scale": 1.5})
        disk = json.loads((self.root / "runs/image_workflow.json").read_text())
        self.assertEqual(disk["schema_version"], 2)
        self.assertEqual(disk["dataset_dir"], "data/processed/demo")
        self.assertFalse(Path(disk["selected_checkpoint"]).is_absolute())
        destination = self.root.with_name("relocated")
        self.root.rename(destination)
        state = load_workflow(destination)
        selected = load_selection(destination)
        self.assertEqual(Path(state["dataset_dir"]), destination / "data/processed/demo")
        self.assertTrue(Path(selected["checkpoint"]).is_relative_to(destination))
        self.assertEqual(selected["checkpoint_sha256"], saved["checkpoint_sha256"])
        self.assertEqual(selected["sampling"], {"sampling_steps": 4, "guidance_scale": 1.5})
        self.assertEqual(workflow_status(destination)["next_step"], "06_generate_terrain")

    def test_legacy_paths_rebase_only_with_explicit_recorded_root(self):
        self.publish()
        path = self.root / "runs/image_workflow.json"
        old = json.loads(path.read_text())
        old.update(schema_version=1, project_root="/old/computer/project",
                   dataset_dir="/old/computer/project/data/processed/demo")
        path.write_text(json.dumps(old))
        self.assertEqual(load_workflow(self.root)["dataset_dir"], str(self.data))
        old.pop("project_root")
        path.write_text(json.dumps(old))
        with self.assertRaisesRegex(FileNotFoundError, "no replacement is guessed"):
            load_workflow(self.root)

    def test_legacy_relative_workflow_without_plan_stays_compatible(self):
        self.publish()
        path = self.root / "runs/image_workflow.json"
        old = json.loads(path.read_text())
        old["schema_version"] = 1
        old.pop("project_root")
        path.write_text(json.dumps(old))
        self.assertEqual(load_workflow(self.root)["dataset_dir"], str(self.data))
        self.assertFalse((self.root / "runs/image_plan.json").exists())

    def test_fingerprint_change_is_not_hidden_by_path_resolution(self):
        self.publish()
        metadata_path = self.data / "dataset.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["generation_config"]["seed"] += 1
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_workflow(self.root)

    def test_active_run_is_default_and_unrelated_style_run_is_excluded(self):
        self.publish()
        baseline = self.checkpoint()
        unrelated = self.checkpoint("baseline_style_consistency", "ddpm")
        selected = self.checkpoint("experiment_v1")
        self.assertEqual(get_checkpoints(self.root), {"unet_seed42": str(selected)})
        self.assertEqual(get_checkpoints(self.root, "baseline"), {"unet_seed42": str(baseline), "style_ddpm_seed42": str(unrelated)})

    def test_family_filter_does_not_require_paused_architecture_files(self):
        self.publish()
        baseline = self.checkpoint()
        paused = self.checkpoint("baseline", "ddpm")
        style = self.checkpoint("baseline_style_consistency", "unet")
        paused.unlink()  # The recorded alternative can be offline while UNet is evaluated.
        self.assertEqual(get_checkpoints(self.root, "baseline", families=("unet",)),
                         {"unet_seed42": str(baseline), "style_unet_seed42": str(style)})
        self.assertEqual(get_checkpoints(self.root, "baseline", families=("unet",),
                                         include_style_ablation=False),
                         {"unet_seed42": str(baseline)})
        with self.assertRaises(FileNotFoundError):
            get_checkpoints(self.root, "baseline")
        for families in ((), ("unet", "unet"), ("unknown",)):
            with self.subTest(families=families), self.assertRaises(ValueError):
                get_checkpoints(self.root, "baseline", families=families)

    def test_new_checkpoint_or_active_run_invalidates_selection(self):
        self.publish()
        first = self.checkpoint()
        save_selection(self.root, first, evaluation_id="val-v1")
        self.checkpoint("experiment_v2")
        with self.assertRaisesRegex(FileNotFoundError, "05_evaluate_models"):
            load_selection(self.root)
        self.assertTrue(first.is_file())

    def test_rewriting_checkpoint_bytes_invalidates_selection(self):
        self.publish()
        checkpoint = self.checkpoint()
        save_selection(self.root, checkpoint, evaluation_id="val-v1")
        checkpoint.write_bytes(b"different but valid-looking checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            load_selection(self.root)

    def test_selection_rejects_external_checkpoint_test_split_and_bad_sampling(self):
        self.publish()
        checkpoint = self.checkpoint()
        outside = self.root / "unregistered.pt"; outside.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "does not belong"):
            save_selection(self.root, outside, evaluation_id="val-v1")
        with self.assertRaisesRegex(ValueError, "validation"):
            save_selection(self.root, checkpoint, evaluation_id="test-v1", split="test")
        with self.assertRaisesRegex(ValueError, "sampling"):
            save_selection(self.root, checkpoint, evaluation_id="val-v1", sampling={"sampling_steps": 0, "guidance_scale": 1.})

    def test_status_reports_first_missing_stage_without_torch(self):
        self.assertEqual(workflow_status(self.root)["next_step"], "00_environment")
        self.plan()
        self.assertEqual(workflow_status(self.root)["next_step"], "02_build_dataset")
        self.publish()
        self.assertEqual(workflow_status(self.root)["next_step"], "04_train_models")
        self.checkpoint()
        self.assertEqual(workflow_status(self.root)["next_step"], "05_evaluate_models")

    def test_plan_validates_types_before_writing_and_detects_manual_tampering(self):
        for key, value in (("views", 0), ("seed", -1), ("terrain_count", True), ("styles", []), ("unity_trees", "false")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.plan(**{key: value})
        self.plan()
        path = self.root / "runs/image_plan.json"
        value = json.loads(path.read_text()); value["views"] += 1
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "Plan contents changed"):
            load_plan(self.root)


if __name__ == "__main__":
    unittest.main()
