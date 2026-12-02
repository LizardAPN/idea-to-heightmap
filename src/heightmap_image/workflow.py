"""Thin notebook orchestration; data/model logic stays in importable modules."""

from __future__ import annotations

import importlib.util
import copy
import hashlib
import json
import math
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import platform
import re
import sys

from .config import FAMILIES, PROFILES, apply_overrides, experiment_config, save_config
from .data import audit_dataset, dataset_fingerprint, sha256_file
from .notebook_registry import project_root


def find_project_root(start=None):
    return project_root(start)


def environment_report():
    report = {"python": sys.version.split()[0], "executable": sys.executable,
              "platform": platform.platform(), "packages": {}}
    for name in ("numpy", "scipy", "PIL", "matplotlib", "yaml", "torch", "nbformat", "nbclient", "ipykernel"):
        report["packages"][name] = importlib.util.find_spec(name) is not None
    if report["packages"]["torch"]:
        import torch
        report.update(torch=str(torch.__version__), cuda_available=torch.cuda.is_available(),
                      torch_cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    try:
        from .unity import detect_unity_editor
        report["unity_editor"] = str(detect_unity_editor())
    except FileNotFoundError:
        report["unity_editor"] = None
    return report


def save_workflow(root, values):
    """Record portable artifacts; changed upstream inputs invalidate selection.

    Only an explicit dataset_dir + dataset_fingerprint publication from step 02
    binds a corpus to the current plan. Merely opening/saving a plan never adopts
    an old corpus, and no existing data or run directory is deleted.
    """
    root = find_project_root(root)
    if not isinstance(values, dict):
        raise ValueError("Workflow values must be a dictionary")
    path = root / "runs/image_workflow.json"
    stored = _read_json(path) if path.exists() else {}
    if stored and stored.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported notebook workflow schema")
    previous = _workflow_paths(stored, lambda value: _resolve_path(root, value, stored.get("project_root")))
    incoming = _workflow_paths(values, lambda value: _resolve_path(root, value))
    registration = "dataset_dir" in incoming and "dataset_fingerprint" in incoming
    if ("dataset_dir" in incoming) != ("dataset_fingerprint" in incoming):
        raise ValueError("Step 02_build_dataset must save dataset_dir and dataset_fingerprint together")
    if any(key in incoming and incoming[key] != previous.get(key) for key in ("profile", "dataset_fingerprint")):
        previous = {}
    merged = {**previous, **incoming}
    changed_runs = any(key in incoming and incoming[key] != previous.get(key)
                       for key in ("checkpoint_sets", "checkpoints", "active_run_name"))
    if changed_runs:
        for key in ("selection", "selected_checkpoint", "export", "exports"):
            merged.pop(key, None)
    if registration:
        _check_dataset(merged)
        if (root / "runs/image_plan.json").exists():
            plan = load_plan(root)
            if incoming.get("plan_fingerprint", plan["plan_fingerprint"]) != plan["plan_fingerprint"]:
                raise ValueError("Dataset publication uses an older plan; rerun 02_build_dataset")
            _check_dataset_plan(merged, plan)
            if previous.get("plan_fingerprint") != plan["plan_fingerprint"]:
                for key in ("checkpoint_sets", "checkpoints", "active_run_name", "selection", "selected_checkpoint", "export", "exports"):
                    merged.pop(key, None)
            merged["plan_fingerprint"] = plan["plan_fingerprint"]
    elif "plan_fingerprint" in incoming and incoming["plan_fingerprint"] != previous.get("plan_fingerprint"):
        raise ValueError("Only 02_build_dataset may bind a corpus to a new plan")
    merged["schema_version"] = 2
    merged["project_root"] = str(root)
    _check_plan_binding(root, merged)
    _write_json(path, _workflow_paths(merged, lambda value: _store_path(root, value)))
    return merged


def load_workflow(root=None):
    root = find_project_root(root)
    path = root / "runs/image_workflow.json"
    if not path.exists():
        raise FileNotFoundError("Run 02_build_dataset first; runs/image_workflow.json is missing")
    stored = _read_json(path)
    if stored.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported notebook workflow schema")
    # Relative v1 paths and paths explicitly below a recorded project_root are
    # relocatable. A missing legacy absolute path without an origin is not guessed.
    result = _workflow_paths(stored, lambda value: _resolve_path(root, value, stored.get("project_root")))
    result["schema_version"] = 2
    result["project_root"] = str(root)
    _check_dataset(result)
    _check_plan_binding(root, result)
    return result


def _read_json(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resolve_path(root, value, previous_root=None):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Artifact paths must be nonempty strings")
    text = str(value)
    if previous_root:
        # Pure paths also understand a Windows origin when loading on Linux.
        cls = PureWindowsPath if PureWindowsPath(str(previous_root)).is_absolute() else PurePosixPath
        origin, candidate = cls(str(previous_root)), cls(text)
        if candidate.is_absolute() and candidate.is_relative_to(origin):
            return str((root / Path(*candidate.relative_to(origin).parts)).resolve())
    if PureWindowsPath(text).is_absolute() and not Path(text).is_absolute():
        return text  # Explicit foreign external path; do not silently reinterpret it.
    path = Path(text).expanduser()
    return str((path if path.is_absolute() else root / path).resolve())


def _store_path(root, value):
    resolved = _resolve_path(root, value)
    if resolved is None:
        return None
    path = Path(resolved)
    return path.relative_to(root).as_posix() if path.is_absolute() and path.is_relative_to(root) else resolved


def _workflow_paths(values, transform):
    result = copy.deepcopy(values)
    for key in ("dataset_dir", "selected_checkpoint"):
        if key in result:
            result[key] = transform(result[key])
    if "checkpoints" in result:
        result["checkpoints"] = {name: transform(path) for name, path in result["checkpoints"].items()}
    if "checkpoint_sets" in result:
        result["checkpoint_sets"] = {name: {key: transform(path) for key, path in checkpoints.items()}
                                     for name, checkpoints in result["checkpoint_sets"].items()}
    if isinstance(result.get("selection"), dict) and "checkpoint" in result["selection"]:
        result["selection"]["checkpoint"] = transform(result["selection"]["checkpoint"])
    return result


_PLAN_PATHS = ("dem_config", "dem_processed_dir", "unity_editor", "windows_work_dir")
_SIMPLE_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _validate_plan(values):
    if not isinstance(values, dict):
        raise ValueError("Plan must be a dictionary")
    profile = values.get("profile", "smoke")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    result = {"profile": profile, "source_mode": "procedural", "backend": "numpy", "dataset_tag": "v1",
              "seed": 42, "extent_m": 1024., "terrain_count": {"smoke": 12, "pilot": 150, "full": 2000}[profile],
              "views": 4 if profile == "smoke" else 8, "styles": ["natural", "toon", "clay"],
              "dem_config": "configs/kartverket.yaml", "dem_processed_dir": "data/processed/kartverket_dtm4",
              "max_dem_terrains": {"smoke": 6, "pilot": 150, "full": 2000}[profile],
              "unity_editor": None, "windows_work_dir": None, "unity_trees": False}
    unknown = set(values) - set(result) - {"schema_version", "project_root", "plan_fingerprint"}
    if unknown:
        raise ValueError(f"Unknown plan settings: {sorted(unknown)}")
    result.update({key: copy.deepcopy(value) for key, value in values.items() if key in result})
    if result["source_mode"] not in ("procedural", "mixed", "dem") or result["backend"] not in ("numpy", "unity"):
        raise ValueError("Choose source_mode procedural/mixed/dem and backend numpy/unity")
    if not isinstance(result["dataset_tag"], str) or not _SIMPLE_NAME.fullmatch(result["dataset_tag"]):
        raise ValueError("dataset_tag must contain only letters, digits, _ and -")
    for key in ("seed", "terrain_count", "views"):
        if type(result[key]) is not int or result[key] < (1 if key == "views" else 0):
            raise ValueError(f"Invalid integer plan setting: {key}")
    if not 0 <= result["seed"] < 2**32:
        raise ValueError("Plan seed must lie in [0, 2**32)")
    if result["source_mode"] != "dem" and result["terrain_count"] < 3:
        raise ValueError("Procedural/mixed plans require at least three independent terrains")
    if isinstance(result["extent_m"], bool) or not isinstance(result["extent_m"], (int, float)) or not math.isfinite(result["extent_m"]) or result["extent_m"] <= 0:
        raise ValueError("extent_m must be finite and positive")
    result["extent_m"] = float(result["extent_m"])
    styles = result["styles"]
    if not isinstance(styles, (list, tuple)) or not styles or any(style not in ("natural", "toon", "clay") for style in styles) or len(set(styles)) != len(styles):
        raise ValueError("styles must be a nonempty unique subset of natural/toon/clay")
    result["styles"] = list(styles)
    maximum = result["max_dem_terrains"]
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("max_dem_terrains must be None or a positive integer")
    if type(result["unity_trees"]) is not bool:
        raise ValueError("unity_trees must be boolean")
    for key in _PLAN_PATHS:
        value = result[key]
        if value is None and key in ("unity_editor", "windows_work_dir"):
            continue
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{key} must be a nonempty path")
        result[key] = str(value)
    return result


def _plan_digest(portable):
    semantic = {key: value for key, value in portable.items()
                if key not in ("schema_version", "project_root", "plan_fingerprint", "unity_editor", "windows_work_dir")}
    if semantic["backend"] != "unity":
        semantic.pop("unity_trees")
    if semantic["source_mode"] == "procedural":
        for key in ("dem_config", "dem_processed_dir", "max_dem_terrains"):
            semantic.pop(key)
    if semantic["source_mode"] == "dem":
        semantic.pop("terrain_count")
    return hashlib.sha256(json.dumps(semantic, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def save_plan(root, values):
    """Save step 00's recipe without modifying or adopting existing datasets/runs."""
    root = find_project_root(root)
    result = _validate_plan(values)
    for key in _PLAN_PATHS:
        result[key] = _store_path(root, result[key])
    result.update(schema_version=1, project_root=str(root))
    result["plan_fingerprint"] = _plan_digest(result)
    _write_json(root / "runs/image_plan.json", result)
    return load_plan(root)


def load_plan(root=None):
    root = find_project_root(root)
    path = root / "runs/image_plan.json"
    if not path.exists():
        raise FileNotFoundError("Run 00_environment first; runs/image_plan.json is missing")
    stored = _read_json(path)
    if stored.get("schema_version") != 1:
        raise ValueError("Unsupported image plan schema")
    result = _validate_plan(stored)
    if _plan_digest(result) != stored.get("plan_fingerprint"):
        raise ValueError("Plan contents changed outside 00_environment; save the plan again")
    for key in _PLAN_PATHS:
        result[key] = _resolve_path(root, result[key], stored.get("project_root"))
    result.update(schema_version=1, project_root=str(root), plan_fingerprint=stored["plan_fingerprint"])
    return result


def _check_dataset(workflow):
    if not workflow.get("dataset_dir") or not workflow.get("dataset_fingerprint"):
        raise ValueError("Workflow has no prepared corpus; run 02_build_dataset")
    path = Path(workflow["dataset_dir"])
    if not (path / "dataset.json").is_file():
        raise FileNotFoundError(f"Dataset is unavailable at its recorded path: {path}. Run 02_build_dataset; no replacement is guessed.")
    if dataset_fingerprint(path) != workflow["dataset_fingerprint"]:
        raise ValueError("Prepared corpus fingerprint changed; rerun 02_build_dataset and its audit")


def _check_plan_binding(root, workflow):
    if (root / "runs/image_plan.json").exists():
        plan = load_plan(root)
        if workflow.get("plan_fingerprint") != plan["plan_fingerprint"]:
            raise ValueError("The plan from 00_environment has not been built yet; run 02_build_dataset before continuing")


def _check_dataset_plan(workflow, plan):
    if workflow.get("profile") != plan["profile"] or workflow.get("backend") != plan["backend"]:
        raise ValueError("Prepared dataset profile/backend differs from the plan; run 02_build_dataset")
    metadata = _read_json(Path(workflow["dataset_dir"]) / "dataset.json")
    recipe = metadata.get("generation_config", {})
    dimensions = experiment_config("unet", plan["profile"])["data"]
    expected = {"terrain_count": 0 if plan["source_mode"] == "dem" else plan["terrain_count"],
                "height_size": dimensions["height_size"],
                "views": plan["views"], "styles": plan["styles"], "seed": plan["seed"], "extent_m": plan["extent_m"],
                "max_dem_terrains": plan["max_dem_terrains"] if plan["source_mode"] in ("dem", "mixed") else None}
    if plan["backend"] == "numpy":
        expected["image_size"] = dimensions["image_size"]
    if any(recipe.get(key) != value for key, value in expected.items()):
        raise ValueError("Prepared corpus recipe differs from the current plan; rerun 02_build_dataset")
    if metadata.get("status") != "complete" or str(metadata.get("renderer", "")).startswith("unity") != (plan["backend"] == "unity"):
        raise ValueError("Prepared renderer is incomplete or differs from the plan; rerun 02_build_dataset")
    if plan["backend"] == "unity":
        request = metadata.get("unity_request", {})
        size = request.get("image_size")
        if request.get("trees") != plan["unity_trees"] or size not in (dimensions["image_size"], [dimensions["image_size"]]*2):
            raise ValueError("Unity capture settings differ from the plan; rerun 02_build_dataset")
    has_dem = recipe.get("processed_fingerprint") is not None
    if has_dem != (plan["source_mode"] in ("dem", "mixed")):
        raise ValueError("Prepared DEM/procedural source differs from the plan; rerun 02_build_dataset")


def get_checkpoints(root=None, run_set=None, include_style_ablation=True, families=None):
    """Return current artifact paths; by default evaluate the active training run."""
    workflow = load_workflow(root)
    selected = run_set or workflow.get("active_run_name")
    if not selected:
        raise FileNotFoundError("No active training run; run 04_train_models first")
    sets = workflow.get("checkpoint_sets", {})
    result = dict(sets.get(selected, {}))
    if not result:
        raise FileNotFoundError(f"No completed checkpoints for {selected}; run 04_train_models")
    if include_style_ablation:
        extra = sets.get(f"{selected}_style_consistency")
        if extra is None and selected == "baseline":
            extra = sets.get("style_consistency", {})
        result.update({"style_" + key: value for key, value in (extra or {}).items()})
    if families is not None:
        families = tuple(families)
        if not families or len(set(families)) != len(families) or any(f not in FAMILIES for f in families):
            raise ValueError("families must be a nonempty unique subset of unet, ddpm, ldm, dit")
        result = {name: path for name, path in result.items()
                  if any(name.startswith(f"{family}_seed") or name.startswith(f"style_{family}_seed")
                         for family in families)}
        if not result:
            raise FileNotFoundError(f"No checkpoints for selected families {families} in {selected}")
    for name, path in result.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Checkpoint {name} is missing: {path}. Restore the run or rerun 04_train_models")
    return result


def save_selection(root, checkpoint, *, run_set=None, evaluation_id, metric="rmse_m", split="val", sampling=None):
    """Publish step 05's selection, tying it to the current corpus/run and bytes."""
    root = find_project_root(root)
    workflow = load_workflow(root)
    selected = run_set or workflow.get("active_run_name")
    if split != "val" or not isinstance(metric, str) or not metric or not isinstance(evaluation_id, str) or not evaluation_id:
        raise ValueError("Model selection must name a validation metric and evaluation_id")
    checkpoint = _resolve_path(root, checkpoint)
    candidates = get_checkpoints(root, selected)
    if checkpoint not in candidates.values():
        raise ValueError("Selected checkpoint does not belong to the evaluated run set")
    if sampling is not None:
        if not isinstance(sampling, dict) or set(sampling) != {"sampling_steps", "guidance_scale"}:
            raise ValueError("sampling requires exactly sampling_steps and guidance_scale")
        steps, guidance = sampling["sampling_steps"], sampling["guidance_scale"]
        if type(steps) is not int or steps < 1 or isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or guidance < 0:
            raise ValueError("Invalid selected sampling settings")
        sampling = {"sampling_steps": steps, "guidance_scale": float(guidance)}
    selection = {"checkpoint": checkpoint, "run_set": selected, "evaluation_id": evaluation_id,
                 "metric": metric, "split": split, "checkpoint_sha256": sha256_file(checkpoint),
                 "dataset_fingerprint": workflow["dataset_fingerprint"],
                 "plan_fingerprint": workflow.get("plan_fingerprint"),
                 "active_run_name": workflow.get("active_run_name"), "sampling": sampling}
    save_workflow(root, {"selected_checkpoint": checkpoint, "selection": selection})
    return selection


def load_selection(root=None):
    root = find_project_root(root)
    workflow = load_workflow(root)
    selection = workflow.get("selection")
    if not isinstance(selection, dict) or not selection.get("checkpoint_sha256"):
        raise FileNotFoundError("No verified model selection; run 05_evaluate_models first")
    if selection.get("split") != "val" or not selection.get("evaluation_id") or not selection.get("metric"):
        raise ValueError("Selection has no valid validation provenance; rerun 05_evaluate_models")
    for field in ("dataset_fingerprint", "plan_fingerprint", "active_run_name"):
        if selection.get(field) != workflow.get(field):
            raise ValueError("Selected model is stale; rerun 05_evaluate_models for the current workflow")
    candidates = get_checkpoints(root, selection["run_set"])
    checkpoint = selection["checkpoint"]
    if checkpoint not in candidates.values() or sha256_file(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed; rerun 05_evaluate_models")
    if workflow.get("selected_checkpoint") != checkpoint:
        raise ValueError("Selected checkpoint pointer is inconsistent; rerun 05_evaluate_models")
    return copy.deepcopy(selection)


def workflow_status(root=None):
    """Read-only stage readiness for notebook navigation; never imports Torch."""
    root = find_project_root(root)
    result = {"plan_ready": False, "dataset_ready": False, "training_ready": False,
              "selection_ready": False, "active_run_name": None, "next_step": "00_environment", "error": None}
    try:
        load_plan(root)
        result.update(plan_ready=True, next_step="02_build_dataset")
        workflow = load_workflow(root)
        result.update(dataset_ready=True, active_run_name=workflow.get("active_run_name"), next_step="04_train_models")
        get_checkpoints(root)
        result.update(training_ready=True, next_step="05_evaluate_models")
        load_selection(root)
        result.update(selection_ready=True, next_step="06_generate_terrain")
    except (FileNotFoundError, ValueError, KeyError) as error:
        result["error"] = str(error)
    return result


def train_suite(root=None, *, families=FAMILIES, seeds=(42,), allow_model_download=False,
                device="auto", style_consistency_weight=0., run_name="baseline",
                config_overrides=None, family_overrides=None, activate_run=True):
    """Notebook Run All entry: completed runs are verified/reused, partial runs resume."""
    from .training import train_experiment
    root = find_project_root(root)
    workflow = load_workflow(root)
    if not families or any(family not in FAMILIES for family in families):
        raise ValueError("Choose one or more of unet, ddpm, ldm, dit")
    if not run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_name):
        raise ValueError("run_name must be a simple directory name")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Choose distinct nonnegative integer experiment seeds")
    if family_overrides is not None and (not isinstance(family_overrides, dict) or
                                         any(k not in FAMILIES for k in family_overrides)):
        raise ValueError("FAMILY_OVERRIDES keys must be unet, ddpm, ldm, or dit")
    audit_dataset(workflow["dataset_dir"])
    results = {}
    for family in families:
        for seed in seeds:
            corpus_id = workflow["dataset_fingerprint"][:12]
            output = root / "runs" / f"image_{workflow['profile']}" / corpus_id / run_name / f"{family}_seed{seed}"
            config = experiment_config(family, workflow["profile"], dataset_dir=workflow["dataset_dir"],
                                       output_dir=output, seed=seed)
            config["encoder"]["allow_download"] = bool(allow_model_download)
            config["training"]["device"] = device
            config["training"]["style_consistency_weight"] = float(style_consistency_weight)
            config = apply_overrides(config, config_overrides)
            config = apply_overrides(config, (family_overrides or {}).get(family))
            key = f"{family}_seed{seed}"
            print(f"\n{key} | profile={workflow['profile']} | encoder={config['encoder']['name']}", flush=True)
            result = train_experiment(config, resume=(output / "checkpoints/last.pt").exists())
            results[key] = result
            # Persist each completed family so a later failed family loses no work.
            checkpoint_sets = dict(workflow.get("checkpoint_sets", {}))
            checkpoint_sets.setdefault(run_name, {}).update({key: result["best_checkpoint"]})
            update = {"checkpoint_sets": checkpoint_sets}
            if activate_run:
                update.update(active_run_name=run_name, checkpoints=checkpoint_sets[run_name])
            workflow = save_workflow(root, update)
    return results


def write_presets(root=None):
    """Materialize editable YAMLs matching the API defaults, without model imports."""
    root = find_project_root(root)
    paths = []
    for profile in ("smoke", "pilot", "full"):
        for family in FAMILIES:
            path = root / "configs/image" / profile / f"{family}.yaml"
            save_config(experiment_config(family, profile, dataset_dir=f"data/processed/image_{profile}_procedural_v1_numpy"), path)
            paths.append(str(path))
    return paths
