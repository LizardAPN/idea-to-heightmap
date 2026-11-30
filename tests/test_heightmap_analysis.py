"""Regression checks for data provenance and truthful failure reporting."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from heightmap_data.analysis import load_manifest, load_patch
from heightmap_data.download import sha256_file
from heightmap_data.__main__ import main


class AnalysisIntegrityTests(unittest.TestCase):
    def test_valid_npz_change_after_manifest_is_detected(self):
        """Changing valid val heights must fail even without NaN or bad shapes."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "patch.npz"
            arrays = {
                "height_m": np.full((1, 4, 4), 100.0, dtype=np.float32),
                "valid_mask": np.ones((1, 4, 4), dtype=bool),
                "land_proxy": np.ones((1, 4, 4), dtype=bool),
                "slope_deg": np.zeros((1, 4, 4), dtype=np.float32),
                "metadata": np.asarray(json.dumps({"split": "val"})),
            }
            np.savez_compressed(path, **arrays)
            record = {
                "patch_id": "validation_patch", "path": path.name,
                "source_id": "validation_source", "region": "validation_region",
                "split": "val", "row": 0, "col": 0, "resolution_m": 30.0,
                "sha256": sha256_file(path),
            }
            (root / "manifest.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            saved_record = load_manifest(root)[0]
            np.testing.assert_array_equal(load_patch(root, saved_record)["height_m"], arrays["height_m"])
            arrays["height_m"][0, 1, 1] = 100.5
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_patch(root, saved_record)

    def test_cli_exit_status_reflects_audit_result(self):
        """An automation must distinguish a saved failed audit from success."""
        with tempfile.TemporaryDirectory() as temporary:
            config = {"paths": {"processed": "data/processed", "reports": "reports"}}
            for passed, expected_code in [(False, 1), (True, 0)]:
                with self.subTest(passed=passed):
                    result = {"checks": {"all_required_checks_passed": passed}}
                    output = io.StringIO()
                    with patch("heightmap_data.__main__.load_config", return_value=config), \
                            patch("heightmap_data.analysis.analyze_dataset", return_value=result), \
                            patch("heightmap_data.__main__.logging.error"), \
                            contextlib.redirect_stdout(output):
                        code = main(["analyze", "--root", temporary, "--config", "unused.yaml"])
                    self.assertEqual(code, expected_code)
                    self.assertEqual(json.loads(output.getvalue())["analysis"]["checks"]["all_required_checks_passed"], passed)


class NotebookFailureTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("nbformat"), "Notebook extra (nbformat) is unavailable")
    def test_early_error_clears_later_outputs_from_previous_run(self):
        """Never mix current failed cells with apparently successful stale plots."""
        import nbformat

        runner_path = Path(__file__).resolve().parents[1] / "scripts" / "execute_data_notebook.py"
        spec = importlib.util.spec_from_file_location("heightmap_notebook_runner_test", runner_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "source.ipynb", Path(temporary) / "executed.ipynb"
            notebook = nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell('raise RuntimeError("intentional test failure")'),
                nbformat.v4.new_code_cell('print("not reached")', execution_count=99,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="STALE RESULT\n")]),
            ])
            nbformat.write(notebook, source)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = runner.execute(source, target)
            executed = nbformat.read(target, as_version=4)
            self.assertEqual(code, 1)
            self.assertFalse(executed.metadata["heightmap_execution"]["success"])
            self.assertEqual(executed.cells[0].outputs[0].output_type, "error")
            self.assertEqual(executed.cells[1].outputs, [])
            self.assertIsNone(executed.cells[1].execution_count)
            self.assertEqual(nbformat.read(source, as_version=4).cells[1].execution_count, 99)


if __name__ == "__main__":
    unittest.main()
