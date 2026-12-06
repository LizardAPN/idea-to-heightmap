"""Controlled UNet data, target-resolution and token-resolution experiments.

This study owns new data/runs and a frozen common physical benchmark. It never
rebinds the original workflow dataset or activates a checkpoint. Planning is
read-only and has no Torch import; the notebook runs an explicit preflight
before expensive native-resolution rendering.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re

from .config import config_fingerprint, load_config, experiment_config, validate_config
from .data import dataset_fingerprint, load_records, sha256_file
from .workflow import find_project_root, load_plan, load_workflow


PROTOCOL = "unet-geometry-detail-v1"
VARIANTS = ("legacy", "geometry", "detail", "tokens", "ultra", "losses")
DEFAULT_VARIANTS = VARIANTS[:5]
_LABELS = {
    "legacy": "Контроль: прежняя геометрия и камеры",
    "geometry": "Новые формы островов и обзорные камеры",
    "detail": "Более подробная целевая карта высот",
    "tokens": "Более плотная сетка RGB-токенов",
    "ultra": "Максимальное нативное разрешение высот",
    "losses": "Отдельная абляция multiscale + normal loss",
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _identifier(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", value) is None:
        raise ValueError(f"{name} must be 1–32 ASCII letters, digits, '_' or '-'")
    return value


def _inside(root, value):
    path = Path(value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Study path escapes the project")
    return path


def _prior_baseline(root, workflow, seed):
    checkpoint = workflow.get("checkpoint_sets", {}).get("baseline", {}).get(f"unet_seed{seed}")
    if not checkpoint:
        return {}
    path = _inside(root, checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Recorded previous baseline is missing: {path}")
    config = load_config(path.parent.parent / "config.yaml")
    result = _read(path.parent.parent / "result.json")
    if (config["family"] != "unet" or not result.get("completed")
            or result.get("config_fingerprint") != config_fingerprint(config)
            or result.get("data_fingerprint") != workflow.get("dataset_fingerprint")):
        raise ValueError("Previous baseline is incomplete or belongs to different training data")
    return {"previous_baseline": {"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
            "training_dataset_dir": str(_inside(root, workflow["dataset_dir"])),
            "training_data_fingerprint": result["data_fingerprint"],
            "config_fingerprint": config_fingerprint(config), "config": config,
            "role": "historical_reference_not_equal_budget_ablation"}}


def plan_geometry_detail_study(root=None, *, profile=None, tag="v1", seed=42,
                               data_seed=1042, benchmark_seed=2042, terrain_count=None,
                               benchmark_terrain_count=None, views=None, epochs=None,
                               image_size=None, extent_m=None, variants=DEFAULT_VARIANTS,
                               device="auto", allow_model_download=False,
                               encoder_local_repo=None, encoder_weights_path=None,
                               include_previous_baseline=True, include_legacy_validation=True):
    """Describe independent native-resolution corpora and a controlled UNet matrix.

    Data seeds differ from optimizer seed. All new arms have the same number of
    train geometries/views/styles, batch accumulation and maximum epoch budget.
    Actual updates and runtime remain reported because early stopping can differ.
    Historical checkpoints are labelled references, not matched-budget controls.
    """
    root = find_project_root(root).resolve()
    workflow = load_workflow(root) if (root / "runs/image_workflow.json").is_file() else {}
    original_plan = load_plan(root) if (root / "runs/image_plan.json").is_file() else {}
    profile = profile or workflow.get("profile") or original_plan.get("profile", "smoke")
    if profile not in ("smoke", "pilot", "full"):
        raise ValueError("profile must be smoke, pilot or full")
    smoke = profile == "smoke"
    _identifier(tag, "tag")
    for name, value in (("seed", seed), ("data_seed", data_seed), ("benchmark_seed", benchmark_seed)):
        _positive_integer(value, name, 0)
    if data_seed == benchmark_seed:
        raise ValueError("Training and independent benchmark require different geometry seeds")
    for value in (allow_model_download, include_previous_baseline, include_legacy_validation):
        if type(value) is not bool:
            raise ValueError("Study boolean flags must be explicit booleans")
    variants = tuple(variants)
    if not variants or len(set(variants)) != len(variants) or any(v not in VARIANTS for v in variants):
        raise ValueError(f"variants must be a unique nonempty subset of {VARIANTS}")
    terrain_count = _positive_integer(terrain_count if terrain_count is not None else (12 if smoke else 300), "terrain_count", 3)
    benchmark_terrain_count = _positive_integer(
        benchmark_terrain_count if benchmark_terrain_count is not None else (6 if smoke else 32),
        "benchmark_terrain_count", 3)
    views = _positive_integer(views if views is not None else (2 if smoke else 4), "views")
    epochs = _positive_integer(epochs if epochs is not None else (1 if smoke else 30), "epochs")
    image_size = _positive_integer(image_size if image_size is not None else (64 if smoke else (448 if profile == "full" else 224)), "image_size", 16)
    if not smoke and image_size % 14:
        raise ValueError("DINO input image_size must be divisible by 14")
    extent = extent_m if extent_m is not None else workflow.get("extent_m", original_plan.get("extent_m", 1024.))
    if isinstance(extent, bool) or not isinstance(extent, (int, float)) or not math.isfinite(extent) or extent <= 0:
        raise ValueError("extent_m must be a positive finite physical extent")
    low, detail, native = (16, 32, 64) if smoke else (64, 128, 256)
    low_tokens, high_tokens = (4, 8) if smoke else (8, 16)
    styles = ["natural", "toon"] if smoke else ["natural", "toon", "clay"]
    data_spec = {"protocol": PROTOCOL, "profile": profile, "terrain_count": terrain_count,
                 "benchmark_terrain_count": benchmark_terrain_count, "master_height_size": native,
                 "image_size": image_size, "views": views, "styles": styles,
                 "data_seed": data_seed, "benchmark_seed": benchmark_seed, "extent_m": float(extent),
                 "geometry_recipe": "islands_v2", "camera_recipe": "overview_v2"}
    data_id = _digest(data_spec)[:16]
    data_root = root / "data/processed/geometry_detail" / profile / data_id
    recipes = {}
    for name, geometry, camera, count, gen_seed in (
        ("legacy_master", "legacy", "legacy", terrain_count, data_seed),
        ("geometry_master", "islands_v2", "overview_v2", terrain_count, data_seed),
        ("benchmark_master", "islands_v2", "overview_v2", benchmark_terrain_count, benchmark_seed),
    ):
        if name == "legacy_master" and "legacy" not in variants:
            continue
        recipes[name] = {"output_dir": str(data_root / name), "terrain_count": count,
                         "height_size": native, "image_size": image_size, "views": views,
                         "styles": styles, "seed": gen_seed, "extent_m": float(extent),
                         "geometry_recipe": geometry, "camera_recipe": camera}
        if name == "benchmark_master":
            recipes[name]["split_counts"] = {"train": 1, "val": count - 2, "test": 1}
    historical = _prior_baseline(root, workflow, seed) if include_previous_baseline else {}
    prior_encoder = next(iter(historical.values()), {}).get("config", {}).get("encoder", {})
    models, derivatives = {}, {}
    for variant in variants:
        master = "legacy_master" if variant == "legacy" else "geometry_master"
        size = low if variant in ("legacy", "geometry") else (native if variant == "ultra" else detail)
        data_key = master if size == native else f"{master.removesuffix('_master')}_h{size}"
        if size != native:
            derivatives[data_key] = {"source": master, "output_dir": str(data_root / data_key), "height_size": size}
        dataset_dir = recipes[master]["output_dir"] if size == native else derivatives[data_key]["output_dir"]
        config = experiment_config("unet", profile, dataset_dir=dataset_dir, seed=seed)
        config["data"].update(image_size=image_size, height_size=size, augment=True, appearance_policy="appearance_v1")
        config["encoder"].update(name="tiny" if smoke else "dinov2_vits14", token_dim=32 if smoke else 128,
                                 token_grid=high_tokens if variant in ("tokens", "ultra", "losses") else low_tokens,
                                 freeze=not smoke, allow_download=allow_model_download)
        if not smoke:
            compatible = prior_encoder.get("name") == config["encoder"]["name"] and prior_encoder.get("repo") == config["encoder"]["repo"]
            for field, explicit in (("local_repo", encoder_local_repo), ("weights_path", encoder_weights_path)):
                value = explicit if explicit is not None else (prior_encoder.get(field) if compatible else None)
                if value is not None:
                    config["encoder"][field] = str(Path(value).expanduser().resolve())
        feature_grid = (image_size + 7) // 8 if smoke else image_size // 14
        if config["encoder"]["token_grid"] > feature_grid:
            raise ValueError("Requested token grid exceeds actual encoder feature grid; increase image_size, do not upsample tokens")
        # Decoder capacity is fixed across resolution arms; the historical full
        # preset's larger encoder/decoder must not become a hidden confounder.
        config["model"].update(base_channels=8 if smoke else 32,
                                channel_mults=[1, 2] if smoke else [1, 2, 4],
                                attention_levels=[1] if smoke else [2], num_res_blocks=1)
        config["training"].update(device=device, epochs=epochs, early_stopping_patience=epochs,
                                   batch_size=2, grad_accumulation=1 if smoke else 4,
                                   style_consistency_weight=0.)
        if variant == "ultra" and not smoke:
            config["training"].update(batch_size=1, grad_accumulation=8)
        if variant == "losses":
            config["training"].update(multiscale_weight=.1, multiscale_factors=[2, 4], normal_weight=.05)
        config = validate_config(config)
        models[variant] = {"label": _LABELS[variant], "data_key": data_key, "config": config,
                           "config_fingerprint": config_fingerprint(config)}
    legacy = None
    if include_legacy_validation and workflow.get("dataset_dir") and workflow.get("dataset_fingerprint"):
        legacy = {"dataset_dir": str(_inside(root, workflow["dataset_dir"])),
                  "dataset_fingerprint": workflow["dataset_fingerprint"]}
    request = {"protocol": PROTOCOL, "profile": profile, "tag": tag, "seed": seed,
               "data_id": data_id, "data_spec": data_spec,
               "config_fingerprints": {name: model["config_fingerprint"] for name, model in models.items()},
               "historical_checkpoint_hashes": {name: item["checkpoint_sha256"] for name, item in historical.items()},
               "legacy_validation_fingerprint": legacy["dataset_fingerprint"] if legacy else None,
               "initialization": "fresh_trainable_weights_fixed_seed_same_pretrained_encoder",
               "comparison": "data_recipe_then_target_grid_then_token_grid_then_native_256"}
    study_id = _digest(request)[:16]
    study_dir = root / "runs/geometry_detail" / profile / data_id / study_id
    for name, model in models.items():
        model["config"]["output_dir"] = str(study_dir / "models" / name)
        model["checkpoint"] = str(study_dir / "models" / name / "checkpoints/best.pt")
    return {"schema_version": 1, "study_id": study_id, "data_id": data_id, "profile": profile,
            "project_root": str(root), "request": request, "recipes": recipes, "derivatives": derivatives,
            "models": models, "historical": historical, "legacy_validation": legacy,
            "study_dir": str(study_dir), "data_root": str(data_root),
            "report_dir": str(root / "reports/geometry_detail" / profile / data_id / study_id),
            "reference_output_root": str(root / "outputs/geometry_detail" / profile / data_id / study_id),
            "note": "Native 256 truth is rendered before lower-resolution targets. Fixed RGB/cameras across resolution arms. "
                    "New arms have equal maximum epochs and effective batch; actual updates/time are measured. "
                    "Historical model is descriptive, not matched-budget. Selection stays unchanged."}


def _verify_plan(plan):
    root = find_project_root(plan["project_root"]).resolve()
    if (plan.get("schema_version") != 1 or plan["request"].get("protocol") != PROTOCOL
            or plan["study_id"] != _digest(plan["request"])[:16]
            or plan["data_id"] != _digest(plan["request"]["data_spec"])[:16]
            or plan["profile"] != plan["request"]["profile"]):
        raise ValueError("Geometry detail study identity changed")
    expected = root / "runs/geometry_detail" / plan["profile"] / plan["data_id"] / plan["study_id"]
    if _inside(root, plan["study_dir"]) != expected:
        raise ValueError("Unexpected study output path")
    if set(plan["models"]) != set(plan["request"]["config_fingerprints"]):
        raise ValueError("Study variants changed")
    for name, model in plan["models"].items():
        config = validate_config(model["config"])
        if (config_fingerprint(config) != model["config_fingerprint"]
                or model["config_fingerprint"] != plan["request"]["config_fingerprints"][name]
                or _inside(root, config["output_dir"]) != expected / "models" / name
                or _inside(root, model["checkpoint"]) != expected / "models" / name / "checkpoints/best.pt"):
            raise ValueError("Study model configuration or output changed")
        key = model["data_key"]
        dataset = plan["recipes"].get(key, plan["derivatives"].get(key))
        if dataset is None or _inside(root, config["data"]["root"]) != _inside(root, dataset["output_dir"]):
            raise ValueError("Study model dataset binding changed")
    for field, prefix in (("data_root", "data/processed/geometry_detail"),
                          ("report_dir", "reports/geometry_detail"),
                          ("reference_output_root", "outputs/geometry_detail")):
        expected_path = root / prefix / plan["profile"] / plan["data_id"]
        if field != "data_root":
            expected_path /= plan["study_id"]
        if _inside(root, plan[field]) != expected_path:
            raise ValueError(f"Unexpected {field}")
    for key, recipe in {**plan["recipes"], **plan["derivatives"]}.items():
        if _inside(root, recipe["output_dir"]) != Path(plan["data_root"]) / key:
            raise ValueError("Dataset output path changed")
    spec = plan["request"]["data_spec"]
    expected_masters = {"geometry_master", "benchmark_master"} | ({"legacy_master"} if "legacy" in plan["models"] else set())
    if set(plan["recipes"]) != expected_masters:
        raise ValueError("Native dataset recipes changed")
    for key, recipe in plan["recipes"].items():
        expected_recipe = {"output_dir": str(Path(plan["data_root"]) / key),
            "terrain_count": spec["benchmark_terrain_count"] if key == "benchmark_master" else spec["terrain_count"],
            "height_size": spec["master_height_size"], "image_size": spec["image_size"], "views": spec["views"],
            "styles": spec["styles"], "seed": spec["benchmark_seed"] if key == "benchmark_master" else spec["data_seed"],
            "extent_m": spec["extent_m"], "geometry_recipe": "legacy" if key == "legacy_master" else "islands_v2",
            "camera_recipe": "legacy" if key == "legacy_master" else "overview_v2"}
        if key == "benchmark_master":
            expected_recipe["split_counts"] = {"train": 1, "val": spec["benchmark_terrain_count"] - 2, "test": 1}
        if recipe != expected_recipe:
            raise ValueError("Native generation recipe differs from the immutable study request")
    expected_derivatives = {}
    for name, model in plan["models"].items():
        master = "legacy_master" if name == "legacy" else "geometry_master"
        size = model["config"]["data"]["height_size"]
        key = master if size == spec["master_height_size"] else f"{master.removesuffix('_master')}_h{size}"
        if model["data_key"] != key:
            raise ValueError("Variant data recipe changed")
        if key != master:
            expected_derivatives[key] = {"source": master, "height_size": size, "output_dir": str(Path(plan["data_root"]) / key)}
    if plan["derivatives"] != expected_derivatives:
        raise ValueError("Derived target recipe changed")
    if {name: item["checkpoint_sha256"] for name, item in plan["historical"].items()} != plan["request"]["historical_checkpoint_hashes"]:
        raise ValueError("Historical checkpoint identity changed")
    for item in plan["historical"].values():
        _inside(root, item["checkpoint"])
        _inside(root, item["training_dataset_dir"])
    legacy = plan.get("legacy_validation")
    if (legacy["dataset_fingerprint"] if legacy else None) != plan["request"]["legacy_validation_fingerprint"]:
        raise ValueError("Legacy regression dataset identity changed")
    if legacy:
        _inside(root, legacy["dataset_dir"])
    return root


def preflight_geometry_detail_study(plan, *, require_training=True):
    """Fail before rendering if required training runtime/pretrained cache is absent."""
    _verify_plan(plan)
    report = {"study_id": plan["study_id"], "status": "ready", "profile": plan["profile"],
              "new_models": len(plan["models"]), "native_height_size": plan["request"]["data_spec"]["master_height_size"],
              "rendered_rgb_count": sum(r["terrain_count"] * r["views"] * len(r["styles"]) for r in plan["recipes"].values()),
              "training_runtime_checked": False}
    if not require_training:
        return report
    report.update(training_runtime(next(iter(plan["models"].values()))["config"]))
    return report


def training_runtime(config):
    """Check the requested device and pretrained encoder before rendering."""
    if importlib.util.find_spec("torch") is None:
        raise ModuleNotFoundError("PyTorch is missing. Use the project's training environment from notebook 00 before rendering this study.")
    import torch
    from .training import choose_device
    device = choose_device(config["training"]["device"])
    if config["encoder"]["name"] != "tiny" and not config["encoder"]["allow_download"]:
        from .encoders import _cached_repo
        options = config["encoder"]
        source = Path(options["local_repo"]) if options.get("local_repo") else _cached_repo(options["repo"])
        weights = Path(options["weights_path"]) if options.get("weights_path") else Path(torch.hub.get_dir()) / "checkpoints" / f"{options['name']}_pretrain.pth"
        if not (source / "hubconf.py").is_file() or not weights.is_file():
            raise FileNotFoundError("Pinned DINOv2 source/weights are not cached. Reuse the baseline environment or explicitly enable ALLOW_MODEL_DOWNLOAD before this study.")
    return {"training_runtime_checked": True, "torch_version": str(torch.__version__), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _progress(event):
    completed, total = event.get("completed_terrains", 0), event.get("total_terrains", 0)
    if event.get("reused") or completed == total or completed == 1 or (completed and completed % 10 == 0):
        print(f"  {event.get('phase', 'data')}: {completed}/{total} terrains" + (" (verified cache)" if event.get("reused") else ""), flush=True)


def _register(plan):
    root = _verify_plan(plan)
    path = Path(plan["study_dir"]) / "plan.json"
    if path.exists() and _read(path).get("request") != plan["request"]:
        raise FileExistsError("Study directory contains a different plan")
    _write(path, plan)
    _write(root / "runs/geometry_detail/latest.json", {"schema_version": 1, "profile": plan["profile"],
           "data_id": plan["data_id"], "study_id": plan["study_id"], "protocol": PROTOCOL})


def prepare_geometry_detail_study(plan, *, render_workers=1):
    """Generate native masters, derive targets, and freeze the two validation suites."""
    from .synthetic import generate_dataset
    from .multires import derive_resolution_dataset
    from .geometry_benchmark import create_geometry_benchmark
    _positive_integer(render_workers, "render_workers")
    _register(plan)
    datasets = {}
    for name, recipe in plan["recipes"].items():
        print(f"Geometry detail data: {name} | native {recipe['height_size']} | {recipe['terrain_count']} terrains", flush=True)
        audit = generate_dataset(**recipe, progress_callback=_progress, reuse_style_geometry=True,
                                 render_workers=render_workers)
        datasets[name] = {"path": recipe["output_dir"], "fingerprint": dataset_fingerprint(recipe["output_dir"]), "audit": audit}
    for name, derivative in plan["derivatives"].items():
        print(f"Target grid: {name} | identical source RGB and cameras", flush=True)
        source = datasets[derivative["source"]]["path"]
        audit = derive_resolution_dataset(source, derivative["output_dir"], height_size=derivative["height_size"], progress_callback=_progress)
        datasets[name] = {"path": derivative["output_dir"], "fingerprint": dataset_fingerprint(derivative["output_dir"]), "audit": audit}
    benchmark_root = Path(plan["study_dir"]) / "benchmarks"
    benchmarks = {"new_geometry": create_geometry_benchmark(datasets["benchmark_master"]["path"],
                   benchmark_root / "new_geometry", split="val", name="new_geometry", boundary_tolerance_m=16.)}
    legacy = plan.get("legacy_validation")
    if legacy:
        if dataset_fingerprint(legacy["dataset_dir"]) != legacy["dataset_fingerprint"]:
            raise ValueError("Original validation corpus changed since study planning")
        benchmarks["legacy_regression"] = create_geometry_benchmark(legacy["dataset_dir"],
               benchmark_root / "legacy_regression", split="val", name="legacy_regression", boundary_tolerance_m=16.)
    record = {"schema_version": 1, "study_id": plan["study_id"], "request": plan["request"],
              "status": "data_ready", "datasets": datasets, "benchmarks": benchmarks,
              "test_evaluated": False, "active_selection_changed": False}
    _write(Path(plan["study_dir"]) / "data.json", record)
    return record


def _prepared(plan):
    _verify_plan(plan)
    path = Path(plan["study_dir"]) / "data.json"
    if not path.is_file():
        raise FileNotFoundError("Prepare geometry detail datasets before training/evaluation")
    record = _read(path)
    if (record.get("schema_version") != 1 or record.get("study_id") != plan["study_id"]
            or record.get("status") != "data_ready" or record.get("request") != plan["request"]):
        raise ValueError("Prepared data receipt differs from this study")
    if set(record["datasets"]) != set(plan["recipes"]) | set(plan["derivatives"]):
        raise ValueError("Prepared dataset set is incomplete or changed")
    for name, item in record["datasets"].items():
        expected = plan["recipes"].get(name, plan["derivatives"].get(name))
        if expected is None or Path(item["path"]).resolve() != Path(expected["output_dir"]).resolve():
            raise ValueError("Prepared dataset path changed")
        if dataset_fingerprint(item["path"]) != item["fingerprint"]:
            raise ValueError("Prepared dataset fingerprint changed")
        metadata = _read(Path(item["path"]) / "dataset.json")
        generation = metadata.get("generation_config", {})
        if name in plan["recipes"]:
            for key, value in expected.items():
                if key == "output_dir":
                    continue
                actual = generation.get(key, "legacy" if key in ("geometry_recipe", "camera_recipe") else None)
                if actual != value:
                    raise ValueError(f"Prepared {name} generation recipe changed: {key}")
        else:
            native = record["datasets"][expected["source"]]
            native_meta = _read(Path(native["path"]) / "dataset.json")
            if (generation.get("source_dataset_fingerprint") != native["fingerprint"]
                    or generation.get("source_generation_sha256") != native_meta.get("config_sha256")
                    or generation.get("source_height_size") != plan["request"]["data_spec"]["master_height_size"]
                    or generation.get("height_size") != expected["height_size"]
                    or generation.get("rgb_policy") != "byte_identical_to_native_source"):
                raise ValueError("Derived dataset no longer belongs to its planned native source")
    expected_suites = {"new_geometry": record["datasets"]["benchmark_master"]}
    if plan.get("legacy_validation"):
        expected_suites["legacy_regression"] = {"path": plan["legacy_validation"]["dataset_dir"],
                                               "fingerprint": plan["legacy_validation"]["dataset_fingerprint"]}
    if set(record.get("benchmarks", {})) != set(expected_suites):
        raise ValueError("Frozen validation suite set is incomplete or changed")
    from .geometry_benchmark import verify_geometry_benchmark
    from .evaluation import balanced_indices
    for name, source in expected_suites.items():
        benchmark = record["benchmarks"][name]
        request = benchmark.get("request", {})
        if (Path(benchmark.get("source_dataset_dir", "")).resolve() != Path(source["path"]).resolve()
                or Path(benchmark.get("output_dir", "")).resolve() != Path(plan["study_dir"]) / "benchmarks" / name
                or request.get("source_dataset_fingerprint") != source["fingerprint"]
                or request.get("name") != name or request.get("split") != "val"
                or request.get("boundary_tolerance_m") != 16.):
            raise ValueError("Frozen validation suite differs from its planned source/protocol")
        source_rows = load_records(source["path"], "val")
        if request.get("sample_ids") != [source_rows[i]["sample_id"] for i in balanced_indices(source_rows)]:
            raise ValueError("Frozen validation suite must contain the complete planned validation set")
        verify_geometry_benchmark(benchmark)
    return record


def train_geometry_detail_study(plan):
    """Resume per arm at epoch boundaries; retain immutable prior checkpoints."""
    data = _prepared(plan)
    from .training import train_experiment
    path = Path(plan["study_dir"]) / "study.json"
    prior = _read(path) if path.is_file() else {}
    if prior and (prior.get("schema_version") != 1 or prior.get("study_id") != plan["study_id"]
                  or prior.get("request") != plan["request"]):
        raise ValueError("Stored training study request changed")
    for name, item in prior.get("models", {}).items():
        checkpoint = Path(plan["models"][name]["checkpoint"])
        if item.get("checkpoint_sha256") and (not checkpoint.is_file() or sha256_file(checkpoint) != item["checkpoint_sha256"]):
            raise ValueError(f"Recorded {name} checkpoint changed or disappeared")
    record = {"schema_version": 1, "study_id": plan["study_id"], "request": plan["request"],
              "status": "training", "models": prior.get("models", {}), "active_selection_changed": False}
    _write(path, record)
    for name, model in plan["models"].items():
        print(f"Geometry detail training: {name} | {model['config']['data']['height_size']} height nodes | {model['config']['encoder']['token_grid']} token grid", flush=True)
        config = copy.deepcopy(model["config"])
        last = Path(config["output_dir"]) / "checkpoints/last.pt"
        result = train_experiment(config, resume=last.is_file())
        expected_data = data["datasets"][model["data_key"]]["fingerprint"]
        if (not result.get("completed") or result.get("data_fingerprint") != expected_data
                or result.get("config_fingerprint") != model["config_fingerprint"]):
            raise RuntimeError(f"{name} has not completed with the planned data/config")
        record["models"][name] = {"checkpoint": model["checkpoint"], "checkpoint_sha256": sha256_file(model["checkpoint"]),
                "training_data_fingerprint": expected_data, "config_fingerprint": model["config_fingerprint"], "result": result}
        _write(path, record)
    record["status"] = "training_complete"
    _write(path, record)
    return record


def geometry_detail_checkpoints(plan):
    data = _prepared(plan)
    receipt_path = Path(plan["study_dir"]) / "study.json"
    if not receipt_path.is_file():
        raise FileNotFoundError("Complete the study training cell first")
    receipt = _read(receipt_path)
    if (receipt.get("schema_version") != 1 or receipt.get("study_id") != plan["study_id"]
            or receipt.get("request") != plan["request"] or receipt.get("status") != "training_complete"
            or set(receipt.get("models", {})) != set(plan["models"])):
        raise ValueError("Training is incomplete or belongs to a different study")
    candidates = {}
    for name, model in plan["models"].items():
        path = Path(model["checkpoint"])
        saved = receipt["models"][name]
        if not path.is_file() or sha256_file(path) != saved["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint bytes changed: {name}")
        result = _read(path.parent.parent / "result.json")
        fingerprint = data["datasets"][model["data_key"]]["fingerprint"]
        if (not result.get("completed") or result.get("data_fingerprint") != fingerprint
                or result.get("config_fingerprint") != model["config_fingerprint"]):
            raise ValueError(f"Training result changed: {name}")
        candidates[name] = {"checkpoint": str(path), "training_dataset_dir": model["config"]["data"]["root"],
                             "checkpoint_sha256": saved["checkpoint_sha256"], "role": "controlled_new_arm"}
    for name, item in plan["historical"].items():
        if (not Path(item["checkpoint"]).is_file() or sha256_file(item["checkpoint"]) != item["checkpoint_sha256"]
                or dataset_fingerprint(item["training_dataset_dir"]) != item["training_data_fingerprint"]):
            raise ValueError("Historical checkpoint or its training data changed")
        candidates[name] = {key: item[key] for key in ("checkpoint", "training_dataset_dir", "checkpoint_sha256", "role")}
    return candidates


def evaluate_geometry_detail_study(plan, *, device="auto", attempt="v1", save_predictions=3):
    from .geometry_benchmark import evaluate_geometry_benchmark, compare_geometry_benchmarks
    _identifier(attempt, "attempt")
    _positive_integer(save_predictions, "save_predictions", 0)
    data = _prepared(plan)
    candidates = geometry_detail_checkpoints(plan)
    request = {"protocol": PROTOCOL, "study_id": plan["study_id"], "attempt": attempt,
               "checkpoint_hashes": {name: c["checkpoint_sha256"] for name, c in candidates.items()},
               "benchmarks": {name: b["benchmark_id"] for name, b in data["benchmarks"].items()},
               "save_predictions": save_predictions, "split": "val"}
    evaluation_id = _digest(request)[:16]
    output = Path(plan["report_dir"]) / attempt / evaluation_id
    receipt = output / "evaluation.json"
    if receipt.is_file() and _read(receipt).get("request") != request:
        raise ValueError("Evaluation directory has a different request")
    record = {"schema_version": 1, "request": request, "study_id": plan["study_id"], "status": "evaluating",
              "suites": {}, "output_dir": str(output), "test_evaluated": False,
              "active_selection_changed": False, "candidate_roles": {name: c["role"] for name, c in candidates.items()}}
    _write(receipt, record)
    for suite_name, benchmark in data["benchmarks"].items():
        reports = {}
        for name, candidate in candidates.items():
            print(f"Frozen {suite_name} validation: {name}", flush=True)
            reports[name] = evaluate_geometry_benchmark(candidate["checkpoint"], benchmark,
                training_dataset_dir=candidate["training_dataset_dir"], candidate_name=name, device=device,
                save_predictions=save_predictions, output_dir=output / suite_name / name)
        comparison = compare_geometry_benchmarks(reports, output_dir=output / suite_name / "comparison")
        record["suites"][suite_name] = {"reports": reports, "comparison": comparison}
        _write(receipt, record)
    record["status"] = "complete"
    record["note"] = "Validation metrics on immutable common targets. Historical baseline has a different training budget. Inspect coastline and reference composition before adoption; no automatic activation."
    _write(receipt, record)
    return record


def geometry_detail_reference_root(plan, *, attempt="v1"):
    _verify_plan(plan)
    _identifier(attempt, "attempt")
    return Path(plan["reference_output_root"]) / attempt


def describe_geometry_detail_study(plan):
    """Bounded, notebook-friendly rows; never dump absolute config dictionaries."""
    _verify_plan(plan)
    rows = []
    for name, model in plan["models"].items():
        c = model["config"]
        rows.append({"variant": name, "height_size": c["data"]["height_size"], "image_size": c["data"]["image_size"],
                     "token_grid": c["encoder"]["token_grid"], "epochs": c["training"]["epochs"],
                     "batch_size": c["training"]["batch_size"], "accumulation": c["training"]["grad_accumulation"],
                     "consistency": c["training"]["style_consistency_weight"],
                     "multiscale_weight": c["training"].get("multiscale_weight", 0.),
                     "normal_weight": c["training"].get("normal_weight", 0.), "label": model["label"]})
    return rows


def plot_geometry_detail_targets(plan):
    """Show the same RGB alongside its native-derived targets, without Torch."""
    import matplotlib.pyplot as plt
    import numpy as np
    from .data import load_numpy_sample
    data = _prepared(plan)
    variants, seen = [], set()
    for name in ("geometry", "detail", "tokens", "ultra", "losses"):
        if name in plan["models"]:
            key = plan["models"][name]["data_key"]
            if key not in seen:
                variants.append((name, key))
                seen.add(key)
    if not variants:
        variants = [("legacy", plan["models"]["legacy"]["data_key"])]
    examples = []
    identity, image_sha, camera = None, None, None
    for name, key in variants:
        directory = data["datasets"][key]["path"]
        rows = load_records(directory, "train")
        row = rows[0] if identity is None else next(r for r in rows if r["sample_id"] == identity)
        if identity is None:
            identity, image_sha, camera = row["sample_id"], row["rgb_sha256"], row["camera"]
        if row["rgb_sha256"] != image_sha or row["camera"] != camera:
            raise ValueError("Resolution arms do not have identical RGB/camera pairs")
        examples.append((name, load_numpy_sample(directory, row)))
    lower = min(float(np.nanmin(sample["height_m"])) for _, sample in examples)
    upper = max(float(np.nanmax(sample["height_m"])) for _, sample in examples)
    fig, axes = plt.subplots(2, len(examples), figsize=(4.2 * len(examples), 7.8), squeeze=False,
                             constrained_layout=True)
    for column, (name, sample) in enumerate(examples):
        height = sample["height_m"].squeeze()
        extent = float(sample["extent_m"])
        axes[0, column].imshow(sample["image"].transpose(1, 2, 0))
        axes[0, column].set_title("Одинаковый исходный RGB")
        axes[0, column].axis("off")
        artist = axes[1, column].imshow(height, cmap="terrain", vmin=lower, vmax=upper,
            extent=(-extent/2, extent/2, -extent/2, extent/2), origin="upper", interpolation="nearest")
        axes[1, column].set(title=f"{name}: {height.shape[0]}×{height.shape[1]} узлов", xlabel="X, м", ylabel="Z, м")
    fig.colorbar(artist, ax=axes[1].tolist(), label="Высота, м", shrink=.8)
    fig.suptitle("Один нативный Terrain → несколько разрешений цели")
    return fig
