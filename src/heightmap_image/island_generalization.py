"""Matched-budget RGB-to-heightmap experiment on independent islands."""
from __future__ import annotations

import copy
from pathlib import Path

from .config import config_fingerprint, validate_config
from .data import dataset_fingerprint, load_records, sha256_file
from .geometry_detail_study import (
    _digest, _identifier, _positive_integer, _progress, _read, _write,
    plan_geometry_detail_study, training_runtime,
)
from .workflow import _resolve_path, find_project_root

PROTOCOL = "island_generalization_v1"
ARMS = ("mixed", "styled", "fusion", "water", "joint")


def _previous(root, latest):
    if not latest:
        return {}, {}, {}
    if latest.get("protocol") != "unet-geometry-detail-v1":
        raise ValueError("Unexpected protocol in stage 08 pointer")
    for key in ("data_id", "study_id"):
        _identifier(latest[key], key)
    old = root / "runs/geometry_detail" / latest["profile"] / latest["data_id"] / latest["study_id"]
    plan, data, study = (_read(old / n) for n in ("plan.json", "data.json", "study.json"))
    if (_digest(plan["request"])[:16] != latest["study_id"] or study["status"] != "training_complete"
            or any(r["study_id"] != latest["study_id"] or r["request"] != plan["request"] for r in (plan, data, study))):
        raise ValueError("Finish the recorded stage 08 or explicitly set include_previous=False")

    def relocate(value):
        path = Path(_resolve_path(root, value, previous_root=plan["project_root"]))
        if not path.is_relative_to(root):
            raise ValueError("Stage 08 path is outside the project")
        return path

    historical, suites = {}, {}
    for name in ("tokens", "legacy", "ultra"):
        if name not in study["models"]:
            continue
        item = study["models"][name]
        model = plan["models"][name]
        dataset = relocate(model["config"]["data"]["root"])
        checkpoint = relocate(item["checkpoint"])
        if (sha256_file(checkpoint) != item["checkpoint_sha256"] or
                dataset_fingerprint(dataset) != item["training_data_fingerprint"] or
                config_fingerprint(model["config"]) != item["config_fingerprint"]):
            raise ValueError(f"Historical inputs changed: {name}")
        historical[name + "08"] = {"checkpoint": str(checkpoint), "checkpoint_sha256": item["checkpoint_sha256"],
                                   "training_dataset_dir": str(dataset)}
    for name in ("new_geometry", "legacy_regression"):
        if name in data["benchmarks"]:
            b = data["benchmarks"][name]
            suites[name] = {"source": str(relocate(b["source_dataset_dir"])), "benchmark_id": b["benchmark_id"],
                            "boundary_tolerance_m": b["request"]["boundary_tolerance_m"]}
    return historical, suites, plan["models"].get("tokens", {}).get("config", {}).get("encoder", {})


def plan_island_generalization(root=None, *, profile=None, tag="v1", seed=42, data_seed=3042,
        benchmark_seed=4042, terrain_count=None, benchmark_terrain_count=None, epochs=None,
        device="auto", allow_model_download=False, include_previous=True, encoder_local_repo=None,
        encoder_weights_path=None):
    root = find_project_root(root).resolve()
    pointer = root / "runs/geometry_detail/latest.json"
    latest = _read(pointer) if include_previous and pointer.is_file() else {}
    profile = profile or latest.get("profile")
    template = plan_geometry_detail_study(root, profile=profile, tag=tag, seed=seed, data_seed=data_seed,
        benchmark_seed=benchmark_seed, epochs=epochs, variants=("tokens",), device=device,
        allow_model_download=allow_model_download, include_previous_baseline=False, include_legacy_validation=False)
    profile = template["profile"]
    smoke = profile == "smoke"
    hist, suites, encoder = _previous(root, latest if latest.get("profile") == profile else {})
    count = _positive_integer(terrain_count if terrain_count is not None else (12 if smoke else 600), "terrain_count", 3)
    diag = _positive_integer(benchmark_terrain_count if benchmark_terrain_count is not None else (8 if smoke else 50), "benchmark_terrain_count", 3)
    styles = ["natural", "toon"] if smoke else ["natural", "toon", "clay"]
    spec = {"protocol": PROTOCOL, "terrain_count": count, "benchmark_terrain_count": diag,
            "data_seed": data_seed, "benchmark_seed": benchmark_seed, "image_size": 64 if smoke else 224,
            "views": 4, "styles": styles, "challenge_styles": styles if smoke else [*styles, "screenprint"],
            "extent_m": template["request"]["data_spec"]["extent_m"], "master_height_size": 64 if smoke else 256,
            "target_height_size": 32 if smoke else 128, "land_fraction_range": [.22, .55],
            "geometry_recipe": "mixed_islands_v3", "camera_recipe": "paired_distance_v1"}
    data_id = _digest(spec)[:16]
    group = Path("island_generalization") / profile / data_id
    data_root = root / "data/processed" / group
    models = {}
    for name in ARMS:
        c = copy.deepcopy(template["models"]["tokens"]["config"])
        c["data"].update(root=str(data_root / "training"), image_size=spec["image_size"],
                         appearance_policy="appearance_v1" if name == "mixed" else "illustration_v1")
        for field, explicit in (("local_repo", encoder_local_repo), ("weights_path", encoder_weights_path)):
            value = explicit or encoder.get(field)
            if value:
                c["encoder"][field] = str(Path(value).expanduser().resolve())
        c["training"]["limit_train_batches"] = 2 if smoke else 1260
        if name in ("fusion", "joint"):
            c["encoder"]["feature_fusion"] = "multilevel"
        if name in ("water", "joint"):
            c["training"].update(water_weight=.10, water_temperature_m=8.)
        c = validate_config(c)
        models[name] = {"config": c, "config_fingerprint": config_fingerprint(c)}
    request = {"protocol": PROTOCOL, "profile": profile, "seed": seed, "tag": tag, "data_spec": spec,
               "data_id": data_id, "checkpoint_rule": "last_completed_epoch_ema",
               "configs": {n: m["config_fingerprint"] for n, m in models.items()},
               "old_checkpoints": {n: h["checkpoint_sha256"] for n, h in hist.items()},
               "old_benchmarks": {n: b["benchmark_id"] for n, b in suites.items()}}
    study_id = _digest(request)[:16]
    suffix = group / study_id
    directory = root / "runs" / suffix
    for name, m in models.items():
        m["config"]["output_dir"] = str(directory / "models" / name)
        m["checkpoint"] = str(directory / "models" / name / "checkpoints/last.pt")
    return {"schema_version": 1, "study_id": study_id, "profile": profile, "data_id": data_id, "request": request,
            "models": models, "historical": hist, "old_suites": suites, "project_root": str(root),
            "study_dir": str(directory), "data_root": str(data_root), "report_dir": str(root / "reports" / suffix),
            "reference_output_root": str(root / "outputs" / suffix)}


def _validate(plan):
    req = plan["request"]
    group = Path("island_generalization") / req["profile"] / plan["data_id"]
    root = Path(plan["project_root"])
    data = root / "data/processed" / group
    suffix = group / plan["study_id"]
    directory = root / "runs" / suffix
    if (req["protocol"] != PROTOCOL or _digest(req)[:16] != plan["study_id"] or
            _digest(req["data_spec"])[:16] != plan["data_id"] or plan["profile"] != req["profile"] or
            set(plan["models"]) != set(ARMS) or Path(plan["study_dir"]) != directory or Path(plan["data_root"]) != data or
            Path(plan["report_dir"]) != root / "reports" / suffix or Path(plan["reference_output_root"]) != root / "outputs" / suffix or
            {n: h["checkpoint_sha256"] for n, h in plan["historical"].items()} != req["old_checkpoints"] or
            {n: b["benchmark_id"] for n, b in plan["old_suites"].items()} != req["old_benchmarks"]):
        raise ValueError("Stage 09 plan identity changed")
    for name, m in plan["models"].items():
        run = directory / "models" / name
        if (Path(m["config"]["output_dir"]) != run or Path(m["checkpoint"]) != run / "checkpoints/last.pt"
                or Path(m["config"]["data"]["root"]) != data / "training"
                or config_fingerprint(m["config"]) != req["configs"][name] or m["config_fingerprint"] != req["configs"][name]):
            raise ValueError(f"Model plan changed: {name}")
    return directory


def preflight_island_generalization(plan):
    _validate(plan)
    return training_runtime(plan["models"]["mixed"]["config"])


def _coverage(directory, split):
    import numpy as np
    from .island_water import water_topology_metrics
    records = load_records(directory, split)
    seen, groups = set(), {}
    for row in records:
        if row["terrain_id"] in seen:
            continue
        seen.add(row["terrain_id"])
        with np.load(directory / row["height_path"], allow_pickle=False) as a:
            h = a["height_m"]
            metrics = water_topology_metrics(h, h, a["valid_mask"], extent_m=row["extent_m"], water_level_m=row["water_level_m"])
        label = row["source"]["base_geometry_recipe"]
        values = groups.setdefault(label, {"terrains": 0, "with_lakes": 0, "with_bay_probes": 0, "land_min": 1., "land_max": 0.})
        values["terrains"] += 1
        values["with_lakes"] += int(metrics["lake_target_count"] > 0)
        values["with_bay_probes"] += int(metrics["bay_target_nodes"] > 0)
        values["land_min"] = min(values["land_min"], metrics["land_fraction_target"])
        values["land_max"] = max(values["land_max"], metrics["land_fraction_target"])
    return {"images": len(records), "terrains": len(seen), "by_base_recipe": groups}


def prepare_island_generalization(plan, *, render_workers=2):
    from .geometry_benchmark import create_geometry_benchmark
    from .multires import derive_resolution_dataset
    from .synthetic import generate_dataset
    directory = _validate(plan)
    s = plan["request"]["data_spec"]
    base = Path(plan["data_root"])
    _write(directory / "plan.json", plan)
    _write(Path(plan["project_root"]) / "runs/island_generalization/latest.json",
           {**{k: plan[k] for k in ("schema_version", "study_id", "data_id", "profile")}, "protocol": PROTOCOL})
    datasets = {}
    for name, count, seed in (("master", s["terrain_count"], s["data_seed"]),
                              ("challenge", s["benchmark_terrain_count"], s["benchmark_seed"])):
        target = base / name
        audit = generate_dataset(target, terrain_count=count, seed=seed, extent_m=s["extent_m"],
            height_size=s["master_height_size"], image_size=s["image_size"], views=s["views"],
            styles=s["challenge_styles"] if name == "challenge" else s["styles"], geometry_recipe=s["geometry_recipe"],
            camera_recipe=s["camera_recipe"], land_fraction_range=s["land_fraction_range"],
            split_counts={"train": 1, "val": count - 2, "test": 1} if name == "challenge" else None,
            reuse_style_geometry=True, render_workers=render_workers, progress_callback=_progress)
        datasets[name] = {"path": str(target), "fingerprint": dataset_fingerprint(target), "audit": audit}
    target = base / "training"
    audit = derive_resolution_dataset(base / "master", target, height_size=s["target_height_size"], progress_callback=_progress)
    datasets["training"] = {"path": str(target), "fingerprint": dataset_fingerprint(target), "audit": audit}
    locations = {"crossed": {"source": str(base / "challenge"), "boundary_tolerance_m": 16.}, **plan["old_suites"]}
    suites = {}
    for name, item in locations.items():
        b = create_geometry_benchmark(item["source"], directory / "benchmarks" / name, name=name,
                                      boundary_tolerance_m=item["boundary_tolerance_m"])
        if item.get("benchmark_id", b["benchmark_id"]) != b["benchmark_id"]:
            raise ValueError(f"Stage 08 benchmark changed: {name}")
        suites[name] = b
    record = {"schema_version": 1, "study_id": plan["study_id"], "request": plan["request"], "status": "data_ready",
              "datasets": datasets, "benchmarks": suites, "normalization": _read(target / "normalization.json"),
              "terrain_coverage": {"training": _coverage(target, "train"), "crossed": _coverage(base / "challenge", "val")}}
    _write(directory / "data.json", record)
    return record


def _receipt(plan, name, status):
    record = _read(_validate(plan) / name)
    if record["request"] != plan["request"] or record["status"] != status or record["study_id"] != plan["study_id"]:
        raise ValueError(f"Stage 09 receipt is incomplete or belongs to another run: {name}")
    return record


def train_island_generalization(plan):
    from .training import train_experiment
    data = _receipt(plan, "data.json", "data_ready")["datasets"]["training"]
    if dataset_fingerprint(data["path"]) != data["fingerprint"]:
        raise ValueError("Training dataset changed")
    path = _validate(plan) / "study.json"
    record = _read(path) if path.exists() else {"schema_version": 1, "request": plan["request"],
              "study_id": plan["study_id"], "models": {}}
    if record["request"] != plan["request"]:
        raise ValueError("Training receipt changed")
    for name, model in plan["models"].items():
        last = Path(model["checkpoint"])
        saved = record["models"].get(name)
        if saved is not None and sha256_file(last) != saved["checkpoint_sha256"]:
            raise ValueError(f"Completed checkpoint changed: {name}")
        print(f"Training {name}", flush=True)
        result = train_experiment(model["config"], resume=last.is_file(), restart_before_first_epoch=True)
        if (not result.get("completed") or Path(result["last_checkpoint"]) != last
                or result["data_fingerprint"] != data["fingerprint"]
                or result["config_fingerprint"] != model["config_fingerprint"]):
            raise ValueError(f"Unexpected training result: {name}")
        record["status"] = "training"
        record["models"][name] = {"result": result, "checkpoint": str(last), "checkpoint_sha256": sha256_file(last),
                                  "training_data_fingerprint": data["fingerprint"]}
        _write(path, record)
    record["status"] = "training_complete"
    _write(path, record)
    return record


def _candidates(plan):
    models = _receipt(plan, "study.json", "training_complete")["models"]
    candidates = dict(plan["historical"])
    for name in ARMS:
        path = plan["models"][name]["checkpoint"]
        saved = models[name]
        if path != saved["checkpoint"] or saved["result"]["last_checkpoint"] != path:
            raise ValueError(f"Wrong checkpoint: {name}")
        candidates[name] = {"checkpoint": path, "checkpoint_sha256": saved["checkpoint_sha256"],
                            "training_dataset_dir": plan["models"][name]["config"]["data"]["root"]}
    for name, c in candidates.items():
        if sha256_file(c["checkpoint"]) != c["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed before evaluation: {name}")
    return candidates


def evaluate_island_generalization(plan, *, attempt="v1", device="auto", save_predictions=3):
    from .generalization_analysis import summarize_generalization
    from .geometry_benchmark import evaluate_geometry_benchmark
    _identifier(attempt, "attempt")
    data = _receipt(plan, "data.json", "data_ready")
    candidates = _candidates(plan)
    output = Path(plan["report_dir"]) / attempt
    source = plan["models"]["mixed"]["config"]["encoder"].get("local_repo")
    reports = {}
    for suite, b in data["benchmarks"].items():
        reports[suite] = {}
        for name, c in candidates.items():
            if name == "ultra08":
                continue
            print(f"Evaluating {suite} / {name}", flush=True)
            reports[suite][name] = evaluate_geometry_benchmark(c["checkpoint"], b, candidate_name=name,
                training_dataset_dir=c["training_dataset_dir"], output_dir=output / suite / name, device=device,
                save_predictions=save_predictions, water_topology=True, local_dino_repo=source)
    record = {"schema_version": 1, "study_id": plan["study_id"], "status": "complete", "output_dir": str(output),
              "summary": summarize_generalization(reports, seed=plan["request"]["seed"]),
              "benchmark_ids": {n: b["benchmark_id"] for n, b in data["benchmarks"].items()},
              "checkpoint_sha256": {n: c["checkpoint_sha256"] for n, c in candidates.items() if n != "ultra08"},
              "test_evaluated": False, "active_selection_changed": False}
    _write(output / "evaluation.json", record)
    return record


def reference_island_generalization(plan, *, attempt="v1", device="auto"):
    from .references import create_reference_manifest, compare_unet_references
    _identifier(attempt, "attempt")
    suite = Path(plan["project_root"]) / "data/references"
    manifest = suite / "manifest.json"
    create_reference_manifest(manifest, suite / "images", extent_m=plan["request"]["data_spec"]["extent_m"])
    return compare_unet_references({n: c["checkpoint"] for n, c in _candidates(plan).items()}, manifest,
        Path(plan["reference_output_root"]) / attempt, device=device, seed=plan["request"]["seed"],
        local_dino_repo=plan["models"]["mixed"]["config"]["encoder"].get("local_repo"))
