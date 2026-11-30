"""A moved checkout and a nested notebook cwd must keep the same artifacts.

These tests cover path contracts and cache receipts only. They do not simulate
or claim numerical model execution when PyTorch is unavailable.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import copy
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from heightmap_image.__main__ import main
from heightmap_image.cli_paths import resolve_config_paths, resolve_project_path, resolve_project_root
from heightmap_image.config import config_fingerprint, experiment_config
from heightmap_image.data import sha256_file
from heightmap_image.domain_eval import _verify_cached
from heightmap_image.evaluation import verify_evaluation_cache


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def create_project(root):
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='idea-to-heightmap'\n", encoding="utf-8")
    (root / "src/heightmap_image").mkdir(parents=True)
    (root / "notebooks/custom/deep").mkdir(parents=True)
    return root


class CliPathContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = create_project(Path(self.temp.name) / "project")

    def tearDown(self):
        self.temp.cleanup()

    def test_root_and_nested_cwd_resolve_the_same_config_data_and_output(self):
        config = experiment_config("ddpm", "smoke", dataset_dir="data/processed/pairs", output_dir="runs/ddpm")
        config["encoder"].update(local_repo="cache/dino", weights_path="cache/weights.pth")
        original = copy.deepcopy(config)
        resolved = []
        for cwd in (self.root, self.root / "notebooks/custom/deep"):
            with working_directory(cwd):
                root = resolve_project_root()
                self.assertEqual(root, self.root)
                self.assertEqual(resolve_project_path("configs/image/smoke/ddpm.yaml", root),
                                 self.root / "configs/image/smoke/ddpm.yaml")
                resolved.append(resolve_config_paths(config, root))
        self.assertEqual(resolved[0], resolved[1])
        self.assertEqual(config, original)
        self.assertEqual(config_fingerprint(resolved[0]), config_fingerprint(original))
        self.assertEqual(resolved[0]["data"]["root"], str(self.root / "data/processed/pairs"))
        self.assertEqual(resolved[0]["encoder"]["local_repo"], str(self.root / "cache/dino"))

    def test_explicit_root_wins_and_invalid_root_is_not_silently_replaced(self):
        other = create_project(Path(self.temp.name) / "other")
        with working_directory(self.root / "notebooks/custom/deep"):
            self.assertEqual(resolve_project_root(other), other)
            with self.assertRaises(FileNotFoundError):
                resolve_project_root(other / "missing")

    def test_absolute_external_paths_and_optional_none_are_preserved(self):
        external = Path(self.temp.name) / "external" / "reference.png"
        self.assertEqual(resolve_project_path(external, self.root), external)
        self.assertIsNone(resolve_project_path(None, self.root))

    def test_cli_audit_accepts_project_root_before_or_after_subcommand(self):
        for argv in (
            ["--project-root", str(self.root), "audit", "data/processed/pairs"],
            ["audit", "data/processed/pairs", "--project-root", str(self.root)],
        ):
            with self.subTest(argv=argv), patch("heightmap_image.data.audit_dataset", return_value={"passed": True}) as audit:
                with working_directory(self.root / "notebooks/custom/deep"), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(argv), 0)
                audit.assert_called_once_with(self.root / "data/processed/pairs")


class RelocatedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = Path(self.temp.name) / "old"
        self.checkpoint = self.old / "runs/demo/checkpoints/best.pt"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"checkpoint bytes used only for checksum contract")
        self.output = self.old / "runs/demo/evaluation/val"
        self.output.mkdir(parents=True)
        np.savez_compressed(self.output / "prediction.npz", prediction_m=np.ones((3, 3)),
                            target_m=np.zeros((3, 3)), visible_mask=np.ones((3, 3), dtype=bool))
        with (self.output / "per_sample.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "terrain_id", "seed", "rmse_m"])
            writer.writeheader()
            writer.writerow({"sample_id": "sample", "terrain_id": "terrain", "seed": 101, "rmse_m": 1.})
        self.report = {
            "request": {"sample_ids": ["sample"], "seeds": [101],
                        "checkpoint_sha256": sha256_file(self.checkpoint)},
            "output_dir": str(self.output), "checkpoint": str(self.checkpoint),
            "metrics": {"rmse_m": 1.},
            "previews": [{"sample_id": "sample", "prediction_path": "prediction.npz"}],
            "files": {name: sha256_file(self.output / name) for name in ("per_sample.csv", "prediction.npz")},
        }
        (self.output / "evaluation.json").write_text(json.dumps(self.report), encoding="utf-8")
        self.new = Path(self.temp.name) / "moved checkout"
        shutil.copytree(self.old, self.new)
        self.new_output = self.new / self.output.relative_to(self.old)
        self.new_checkpoint = self.new / self.checkpoint.relative_to(self.old)

    def tearDown(self):
        self.temp.cleanup()

    def test_reused_report_points_to_new_locations_without_rewriting_receipt(self):
        before = (self.new_output / "evaluation.json").read_bytes()
        original = copy.deepcopy(self.report)
        relocated = verify_evaluation_cache(self.new_output, self.report, self.report["request"],
                                            checkpoint_path=self.new_checkpoint)
        self.assertEqual(relocated["output_dir"], str(self.new_output))
        self.assertEqual(relocated["checkpoint"], str(self.new_checkpoint))
        self.assertEqual(relocated["request"], original["request"])
        self.assertEqual(relocated["files"], original["files"])
        self.assertEqual(relocated["metrics"], original["metrics"])
        self.assertEqual(self.report, original)
        self.assertEqual((self.new_output / "evaluation.json").read_bytes(), before)

    def test_relocation_cannot_replace_the_checkpoint_with_different_bytes(self):
        self.new_checkpoint.write_bytes(b"another model")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            verify_evaluation_cache(self.new_output, self.report, self.report["request"],
                                    checkpoint_path=self.new_checkpoint)

    def test_domain_cache_rebases_only_runtime_locator(self):
        report = {"request": {"style": "fog"}, "output_dir": str(self.output),
                  "files": {"per_sample.csv": sha256_file(self.new_output / "per_sample.csv")},
                  "baseline_metrics": {"rmse_m": 1.}}
        original = copy.deepcopy(report)
        relocated = _verify_cached(self.new_output, report, report["request"])
        self.assertEqual(relocated["output_dir"], str(self.new_output))
        self.assertEqual(relocated["request"], original["request"])
        self.assertEqual(relocated["baseline_metrics"], original["baseline_metrics"])
        self.assertEqual(report, original)


class NotebookExecutionCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts/validate_image_notebooks.py"
        spec = importlib.util.spec_from_file_location("heightmap_notebook_validation_for_tests", path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def notebook(self, source):
        return SimpleNamespace(cells=[SimpleNamespace(cell_type="code", source=source)])

    def test_installer_is_disabled_without_changing_other_parameters_or_unicode(self):
        for initial in ("True", "False"):
            source = f'LABEL = "Проверка"; INSTALL_DEPENDENCIES = {initial}  # install flag\nPROFILE = "smoke"\n'
            notebook = self.notebook(source)
            self.runner._disable_boolean_parameter(notebook, "INSTALL_DEPENDENCIES", required=True)
            self.assertEqual(notebook.cells[0].source,
                             'LABEL = "Проверка"; INSTALL_DEPENDENCIES = False  # install flag\nPROFILE = "smoke"\n')

    def test_dynamic_installer_flag_is_rejected_instead_of_executed(self):
        notebook = self.notebook('INSTALL_DEPENDENCIES = bool(run_unknown_code())')
        with self.assertRaisesRegex(ValueError, "explicit boolean"):
            self.runner._disable_boolean_parameter(notebook, "INSTALL_DEPENDENCIES", required=True)

    def test_missing_required_installer_switch_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Expected one"):
            self.runner._disable_boolean_parameter(self.notebook('PROFILE = "smoke"'),
                                                   "INSTALL_DEPENDENCIES", required=True)

    def test_kernel_gate_rejects_unbounded_or_external_data_profiles(self):
        valid = 'PROFILE = "smoke"\nSOURCE_MODE = "procedural"\nBACKEND = "numpy"'
        self.runner._require_smoke_plan(self.notebook(valid))
        for before, after in (("smoke", "full"), ("procedural", "mixed"), ("numpy", "unity")):
            with self.subTest(change=after), self.assertRaisesRegex(ValueError, "smoke gate"):
                self.runner._require_smoke_plan(self.notebook(valid.replace(before, after)))


if __name__ == "__main__":
    unittest.main()
