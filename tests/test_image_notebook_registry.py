"""A notebook move must preserve stage identity, order and working navigation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from heightmap_image.notebook_registry import load_registry, navigation, notebook_path, ordered_steps, project_root


class NotebookRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "src/heightmap_image").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text("[project]\nname='fixture'\n")
        (self.root / "notebooks").mkdir()
        self.registry = {
            "schema_version": 1, "workflow": "image_terrain",
            "steps": [
                {"id": "environment", "order": 0, "path": "00_environment.ipynb", "title": "Среда", "requires": []},
                {"id": "dataset", "order": 1, "path": "01_dataset.ipynb", "title": "Данные", "requires": ["environment"]},
                {"id": "train", "order": 2, "path": "02_train.ipynb", "title": "Обучение", "requires": ["dataset"]},
            ],
        }
        self.write_registry(self.registry)
        for step in self.registry["steps"]:
            path = self.root / "notebooks" / step["path"]
            path.write_text(json.dumps({"cells": [], "metadata": {"heightmap": {"step_id": step["id"]}}}))

    def tearDown(self):
        self.temporary.cleanup()

    def write_registry(self, document):
        (self.root / "notebooks/workflow.json").write_text(json.dumps(document), encoding="utf-8")

    def test_move_to_arbitrary_nested_directory_preserves_identity_and_navigation(self):
        before = notebook_path(self.root, "train")
        moved = self.root / "notebooks/experiments/terrain studies/model.ipynb"
        moved.parent.mkdir(parents=True)
        before.rename(moved)
        self.assertEqual(notebook_path(self.root, "train"), moved)
        self.assertEqual(notebook_path(self.root, "train", must_exist=False), moved)
        self.assertFalse(before.exists())
        self.assertIn("experiments/terrain%20studies/model.ipynb", navigation(self.root, "dataset"))
        self.assertIn("../../01_dataset.ipynb", navigation(self.root, "train"))
        self.assertEqual([step["id"] for step in ordered_steps(self.root)], ["environment", "dataset", "train"])

    def test_duplicate_step_is_rejected_even_if_default_path_still_exists(self):
        original = notebook_path(self.root, "train")
        duplicate = self.root / "notebooks/copy.ipynb"
        shutil.copy2(original, duplicate)
        with self.assertRaisesRegex(ValueError, "Duplicate notebooks"):
            notebook_path(self.root, "train")

    def test_jupyter_checkpoint_copy_is_not_an_active_stage(self):
        original = notebook_path(self.root, "train")
        checkpoint = original.parent / ".ipynb_checkpoints/train-checkpoint.ipynb"
        checkpoint.parent.mkdir()
        shutil.copy2(original, checkpoint)
        self.assertEqual(notebook_path(self.root, "train"), original)

    def test_creation_path_is_returned_only_for_a_missing_identity(self):
        target = notebook_path(self.root, "train")
        target.unlink()
        self.assertEqual(notebook_path(self.root, "train", must_exist=False), target)
        with self.assertRaises(FileNotFoundError):
            notebook_path(self.root, "train")
        target.write_text(json.dumps({"cells": [], "metadata": {}}))
        with self.assertRaisesRegex(ValueError, "missing metadata"):
            notebook_path(self.root, "train", must_exist=False)

    def test_root_is_resolved_from_deep_notebook_directory_and_file(self):
        folder = self.root / "notebooks/a/b/c"
        folder.mkdir(parents=True)
        self.assertEqual(project_root(folder), self.root)
        self.assertEqual(project_root(notebook_path(self.root, "train")), self.root)

    def test_forward_dependencies_duplicate_ids_and_escaping_paths_are_rejected(self):
        mutations = [
            (0, "requires", ["train"]), (2, "id", "dataset"), (1, "order", 3),
            (1, "path", "../outside.ipynb"), (1, "path", "C:/outside.ipynb"),
        ]
        for index, key, value in mutations:
            with self.subTest(key=key, value=value):
                document = copy.deepcopy(self.registry)
                document["steps"][index][key] = value
                self.write_registry(document)
                with self.assertRaises(ValueError):
                    load_registry(self.root)


if __name__ == "__main__":
    unittest.main()
