"""One ordered notebook contract, independent of user-chosen subdirectories.

This module intentionally depends only on the standard library: the environment
notebook and static validation can discover the workflow before Torch exists.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from urllib.parse import quote

REGISTRY_PATH = Path("notebooks/workflow.json")


def project_root(start=None):
    candidate = Path(start or Path.cwd()).expanduser().resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for root in (candidate, *candidate.parents):
        if (root / "pyproject.toml").is_file() and (root / "src/heightmap_image").is_dir():
            return root
    raise FileNotFoundError("Открой notebook внутри папки idea-to-heightmap или передай корень проекта явно")


def _relative_notebook_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Notebook registry paths must be POSIX relative strings")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or ":" in value or path.suffix != ".ipynb":
        raise ValueError(f"Notebook path must stay inside notebooks/: {value}")
    return path


def load_registry(root=None):
    root = project_root(root)
    document = json.loads((root / REGISTRY_PATH).read_text(encoding="utf-8"))
    if document.get("schema_version") != 1 or document.get("workflow") != "image_terrain":
        raise ValueError("Unsupported notebook workflow registry")
    steps = document.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Notebook workflow must contain ordered steps")
    seen_ids, seen_paths, seen_orders = set(), set(), set()
    for index, step in enumerate(steps):
        step_id = step.get("id")
        if not isinstance(step_id, str) or re.fullmatch(r"[a-z][a-z0-9_]*", step_id) is None:
            raise ValueError("Each notebook needs a stable semantic step ID")
        path = _relative_notebook_path(step.get("path")).as_posix()
        order = step.get("order")
        if type(order) is not int or order != index:
            raise ValueError("Notebook order must be consecutive and start at zero")
        if step_id in seen_ids or path in seen_paths or order in seen_orders:
            raise ValueError("Duplicate notebook identity, path or order in registry")
        dependencies = step.get("requires")
        if not isinstance(dependencies, list) or any(dep not in seen_ids for dep in dependencies):
            raise ValueError(f"{step_id}: dependencies must refer to earlier stages")
        if not isinstance(step.get("title"), str) or not step["title"].strip():
            raise ValueError("Notebook step title is missing")
        seen_ids.add(step_id)
        seen_paths.add(path)
        seen_orders.add(order)
    return document


def ordered_steps(root=None):
    return load_registry(root)["steps"]


def _notebook_step(path):
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read notebook identity: {path}") from exc
    metadata = notebook.get("metadata", {}).get("heightmap", {})
    return metadata.get("step_id")


def notebook_path(root, step_id, *, must_exist=True):
    """Resolve a relocated notebook by metadata, rejecting ambiguous copies.

    The registry's path is the creation/default location. Once a notebook has
    been moved inside notebooks/, its stable metadata ID takes precedence.
    """
    root = project_root(root)
    step = next((entry for entry in ordered_steps(root) if entry["id"] == step_id), None)
    if step is None:
        raise KeyError(f"Unknown notebook step: {step_id}")
    folder = root / "notebooks"
    expected = folder / step["path"]
    matches = []
    for candidate in sorted(folder.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in candidate.parts:
            continue
        if not candidate.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Notebook resolves outside the project: {candidate}")
        if _notebook_step(candidate) == step_id:
            matches.append(candidate)
    if len(matches) > 1:
        locations = ", ".join(str(p.relative_to(root)) for p in matches)
        raise ValueError(f"Duplicate notebooks for step {step_id}: {locations}. Keep one active notebook per ID.")
    if matches:
        return matches[0]
    if expected.exists():
        raise ValueError(f"Notebook {expected} is missing metadata.heightmap.step_id={step_id!r}")
    if must_exist:
        raise FileNotFoundError(f"Missing step {step_id}: expected {expected}; restore the notebook or its stable metadata ID")
    return expected


def navigation(root, step_id):
    """Markdown links use actual locations, including moves into nested folders."""
    root = project_root(root)
    steps = ordered_steps(root)
    position = next((i for i, step in enumerate(steps) if step["id"] == step_id), None)
    if position is None:
        raise KeyError(f"Unknown notebook step: {step_id}")
    current = notebook_path(root, step_id, must_exist=False)
    links = []
    for index, label in ((position-1, "← Предыдущий этап"), (position+1, "Следующий этап →")):
        if 0 <= index < len(steps):
            target = notebook_path(root, steps[index]["id"], must_exist=False)
            relative = Path(os.path.relpath(target, current.parent)).as_posix()
            links.append(f"[{label}: {steps[index]['order']:02d} · {steps[index]['title']}]({quote(relative, safe='/._-')})")
    overview = Path(os.path.relpath(root / "notebooks/README.md", current.parent)).as_posix()
    links.append(f"[Все этапы]({quote(overview, safe='/._-')})")
    return " · ".join(links)


def registry_report(root=None):
    root = project_root(root)
    rows = []
    for step in ordered_steps(root):
        actual = notebook_path(root, step["id"])
        rows.append({**step, "actual_path": actual.relative_to(root).as_posix(),
                     "relocated": actual != root / "notebooks" / step["path"]})
    return rows
