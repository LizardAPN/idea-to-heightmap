"""One project-relative path convention for every RGB CLI command.

    --project-root /path/to/idea-to-heightmap

Relative arguments and relative paths inside experiment YAMLs are rooted in
that project, never in the shell's current notebook subdirectory. YAML loading
itself stays a lossless round-trip; only the CLI's execution copy is resolved.
"""
from __future__ import annotations

import copy
from pathlib import Path

from .notebook_registry import project_root as discover_project_root


def resolve_project_root(project_root=None, *, start=None):
    """Select an explicit root, or discover the checkout containing cwd/code."""
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        try:
            discovered = discover_project_root(root)
        except FileNotFoundError:
            discovered = None
        if discovered != root:
            raise FileNotFoundError(f"--project-root is not an idea-to-heightmap checkout: {root}")
        return root
    candidates = (Path(start or Path.cwd()).resolve(), Path(__file__).resolve().parents[2])
    for candidate in candidates:
        try:
            return discover_project_root(candidate)
        except FileNotFoundError:
            pass
    raise FileNotFoundError("Cannot locate the project; pass --project-root /path/to/idea-to-heightmap")


def resolve_project_path(value, project_root):
    """Return a concrete Path; None keeps optional CLI arguments optional."""
    if value is None:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(project_root) / path).resolve()


def resolve_config_paths(config, project_root):
    """Resolve relocatable fields in a copy, leaving semantic config untouched."""
    result = copy.deepcopy(config)
    result["data"]["root"] = str(resolve_project_path(result["data"]["root"], project_root))
    result["output_dir"] = str(resolve_project_path(result["output_dir"], project_root))
    for key in ("local_repo", "weights_path"):
        if result["encoder"].get(key) is not None:
            result["encoder"][key] = str(resolve_project_path(result["encoder"][key], project_root))
    return result
