"""Stage 10. Fine-tune joint09 with a matched two-view control and one new loss."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

from .config import config_fingerprint, validate_config
from .data import dataset_fingerprint, load_records, sha256_file
from .geometry_detail_study import _digest, _identifier, _positive_integer, _read, _write
from .island_generalization import PROTOCOL as PARENT_PROTOCOL
from .paired_views import DistancePairs
from .workflow import _resolve_path, find_project_root

PROTOCOL = "paired_views_v1"
ARMS = ("control", "paired")


def _parent_directory(root, explicit):
    if explicit is not None:
        return (root / explicit).resolve()
    base = root / "runs/island_generalization"
    if not (base / "latest.json").is_file():
        raise FileNotFoundError("Complete notebook 09 (joint weights and data) or set parent_study_dir.")
    pointer = _read(base / "latest.json")
    if pointer["protocol"] != PARENT_PROTOCOL:
        raise ValueError("Unexpected stage-09 protocol")
    return base.joinpath(*(_identifier(pointer[key], key) for key in ("profile", "data_id", "study_id")))


def plan_paired_study(root=None, *, parent_study_dir=None, epochs=None, consistency_weight=.15,
                      seed=42, device="auto", local_dino_repo=None, learning_rate=None):
    root = find_project_root(root).resolve()
    parent = _parent_directory(root, parent_study_dir)
    plan, data, study = (_read(parent / name) for name in ("plan.json", "data.json", "study.json"))
    request09 = plan["request"]
    profile = plan["profile"]
    if (request09["protocol"] != PARENT_PROTOCOL or profile != request09["profile"]
            or _digest(request09)[:16] != plan["study_id"] or _digest(request09["data_spec"])[:16] != plan["data_id"]
            or data["status"] != "data_ready" or study["status"] != "training_complete"
            or any(r["request"] != request09 or r["study_id"] != plan["study_id"] for r in (data, study))):
        raise ValueError("Expected matching completed stage-09 plan, data and training receipts")

    def relocate(value):
        return Path(_resolve_path(root, value, previous_root=plan["project_root"]))

    model, result = plan["models"]["joint"], study["models"]["joint"]
    checkpoint = parent / "models/joint/checkpoints/last.pt"
    training = relocate(data["datasets"]["training"]["path"])
    fingerprint = dataset_fingerprint(training)
    digest = sha256_file(checkpoint)
    base = copy.deepcopy(model["config"])
    if (digest != result["checkpoint_sha256"] or not result["result"]["completed"]
            or fingerprint != result["training_data_fingerprint"] or fingerprint != data["datasets"]["training"]["fingerprint"]
            or config_fingerprint(base) != request09["configs"]["joint"] or config_fingerprint(base) != result["result"]["config_fingerprint"]
            or result["result"]["data_fingerprint"] != fingerprint or base["family"] != "unet"
            or base["encoder"].get("feature_fusion") != "multilevel" or not base["training"].get("water_weight")):
        raise ValueError("Stage-09 joint checkpoint, data or config differs from the completed run")
    smoke = profile == "smoke"
    rows = load_records(training, "train")
    pair_count = len(DistancePairs(rows, seed))
    # Held-out challenge styles cannot enter the optimization/validation loss
    # or the parent: both stages use the same fingerprinted optimization corpus.
    if "screenprint" in request09["data_spec"]["styles"]:
        raise ValueError("Parent training included screenprint")
    if any(r["style_id"] == "screenprint" for r in load_records(training, "val")):
        raise ValueError("Held-out style occurs in optimization validation")
    benchmarks = {}
    for name, receipt in data["benchmarks"].items():
        stored = _read(parent / "benchmarks" / name / "benchmark.json")
        if receipt != stored or receipt["benchmark_id"] != _digest(receipt["request"])[:16] or receipt["request"]["split"] != "val":
            raise ValueError(f"Expected the original frozen stage-09 validation suite: {name}")
        benchmarks[name] = dict(receipt, source_dataset_dir=str(relocate(receipt["source_dataset_dir"])),
                                output_dir=str(parent / "benchmarks" / name))
    crossed = benchmarks["crossed"]
    challenge = load_records(crossed["source_dataset_dir"], "val")
    if not smoke and not any(row["style_id"] == "screenprint" for row in challenge):
        raise ValueError("The pilot/full crossed suite requires a held-out screenprint style")
    if {r["group_id"] for r in rows}.intersection(r["group_id"] for r in challenge):
        raise ValueError("Crossed validation overlaps optimization islands")
    epochs = _positive_integer(epochs if epochs is not None else (1 if smoke else 8), "epochs")
    if type(consistency_weight) not in (int, float) or not math.isfinite(consistency_weight) or consistency_weight <= 0:
        raise ValueError("consistency_weight must be finite and positive")
    base["seed"] = seed
    base["data"]["root"] = str(training)
    base["training"].update(epochs=epochs, early_stopping_patience=epochs, batch_size=1, device=device,
                            learning_rate=5e-5 if learning_rate is None else learning_rate,
                            parent_checkpoint_sha256=digest)
    base["encoder"]["allow_download"] = False
    if local_dino_repo is not None:
        base["encoder"]["local_repo"] = str((root / Path(local_dino_repo).expanduser()).resolve())
    elif base["encoder"].get("local_repo"):
        base["encoder"]["local_repo"] = str(relocate(base["encoder"]["local_repo"]))
    configs = {}
    for name, weight in (("control", 0.), ("paired", consistency_weight)):
        base["training"]["view_consistency_weight"] = weight
        configs[name] = validate_config(base)
    n = min(pair_count, base["training"]["limit_train_batches"] or pair_count)
    request = {"protocol": PROTOCOL, "parent_study_id": plan["study_id"], "parent_checkpoint_sha256": digest,
               "training_data_fingerprint": fingerprint, "seed": seed, "profile": profile,
               "benchmark_ids": {k: b["benchmark_id"] for k, b in benchmarks.items()},
               "pairing": "same_target_near_far_epoch_style_permutation_v1",
               "holdout_style": None if smoke else "screenprint", "pairs_per_epoch": n,
               "rgb_per_epoch": 2*n, "optimizer_steps_per_epoch": math.ceil(n/base["training"]["grad_accumulation"]),
               "checkpoint_rule": "last_completed_epoch_ema",
               "configs": {k: config_fingerprint(c) for k, c in configs.items()}}
    study_id = _digest(request)[:16]
    suffix = Path("paired_views") / profile / study_id
    study_dir = root / "runs" / suffix
    models = {}
    for name, config in configs.items():
        config["output_dir"] = str(study_dir / "models" / name)
        models[name] = {"config": config, "config_fingerprint": config_fingerprint(config),
                        "checkpoint": str(study_dir / "models" / name / "checkpoints/last.pt")}
    return {"schema_version": 1, "request": request, "study_id": study_id, "profile": profile, "seed": seed,
            "project_root": str(root), "study_dir": str(study_dir), "report_dir": str(root / "reports" / suffix),
            "training_dataset_dir": str(training), "parent_checkpoint": str(checkpoint),
            "parent_checkpoint_sha256": digest, "local_dino_repo": base["encoder"].get("local_repo"),
            "benchmark": crossed, "benchmarks": benchmarks, "models": models}


def validate_paired_plan(plan):
    request = plan["request"]
    suffix = Path("paired_views") / request["profile"] / plan["study_id"]
    root = Path(plan["project_root"])
    directory = root / "runs" / suffix
    if (request["protocol"] != PROTOCOL or _digest(request)[:16] != plan["study_id"]
            or plan["profile"] != request["profile"] or plan["seed"] != request["seed"]
            or plan["parent_checkpoint_sha256"] != request["parent_checkpoint_sha256"]
            or Path(plan["study_dir"]) != directory or Path(plan["report_dir"]) != root / "reports" / suffix
            or plan["benchmark"] != plan["benchmarks"]["crossed"] or set(plan["models"]) != set(ARMS)
            or request["benchmark_ids"] != {k: b["benchmark_id"] for k, b in plan["benchmarks"].items()}):
        raise ValueError("Stage-10 plan identity changed")
    for name, model in plan["models"].items():
        output = directory / "models" / name
        if (config_fingerprint(model["config"]) != request["configs"][name]
                or model["config_fingerprint"] != request["configs"][name]
                or Path(model["config"]["output_dir"]) != output
                or model["config"]["data"]["root"] != plan["training_dataset_dir"]
                or Path(model["checkpoint"]) != output / "checkpoints/last.pt"):
            raise ValueError(f"Stage-10 model plan changed: {name}")
    return directory


def train_paired_study(plan):
    """Epoch-resumable training. Missing parent weights never trigger a fresh model."""
    directory = validate_paired_plan(plan)
    directory.mkdir(parents=True, exist_ok=True)
    # One writer for checkpoints and receipts. OS locks are released if a
    # kernel dies, so an interrupted experiment can resume without cleanup.
    with (directory / ".training.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Could not acquire the training lock for {directory}") from exc
        return _train_locked(plan, directory)


def _train_locked(plan, directory):
    from .training import train_experiment
    request = plan["request"]
    if (sha256_file(plan["parent_checkpoint"]) != request["parent_checkpoint_sha256"]
            or dataset_fingerprint(plan["training_dataset_dir"]) != request["training_data_fingerprint"]):
        raise ValueError("Input checkpoint or training dataset changed")
    if (directory / "plan.json").exists() and _read(directory / "plan.json")["request"] != request:
        raise ValueError("Stage-10 output directory belongs to a different plan")
    _write(directory / "plan.json", plan)
    path = directory / "study.json"
    record = _read(path) if path.exists() else {"schema_version": 1, "study_id": plan["study_id"],
                                                "protocol": PROTOCOL, "request": request, "models": {}}
    if record["request"] != request or record["study_id"] != plan["study_id"]:
        raise ValueError("Stage-10 training receipt changed")
    for name in ARMS:
        model = plan["models"][name]
        last = Path(model["checkpoint"])
        saved = record["models"].get(name)
        if saved and saved["checkpoint_sha256"] != sha256_file(last):
            raise ValueError(f"Completed checkpoint changed: {name}")
        print(f"Training {name} from joint09", flush=True)
        result = train_experiment(model["config"], resume=last.is_file(), initial_checkpoint=plan["parent_checkpoint"],
                                  restart_before_first_epoch=True)
        epochs = model["config"]["training"]["epochs"]
        if (not result["completed"] or result["epoch"] != epochs or result["global_step"] != epochs * request["optimizer_steps_per_epoch"]
                or Path(result["last_checkpoint"]) != last or result["data_fingerprint"] != request["training_data_fingerprint"]
                or result["config_fingerprint"] != model["config_fingerprint"]):
            raise ValueError(f"Incomplete or mismatched training budget: {name}. Inspect history.json for skipped updates.")
        record["models"][name] = {"checkpoint": str(last), "checkpoint_sha256": sha256_file(last), "result": result}
        record["status"] = "training"
        _write(path, record)
    record["status"] = "training_complete"
    _write(path, record)
    return record


def paired_candidates(plan):
    """Resolve final paired/control EMA and the frozen joint09 for evaluation."""
    record = _read(validate_paired_plan(plan) / "study.json")
    if (record["status"] != "training_complete" or record["request"] != plan["request"]
            or record["study_id"] != plan["study_id"] or set(record["models"]) != set(ARMS)):
        raise ValueError("Complete the paired-view training before evaluation")
    candidates = {"joint09": {"checkpoint": plan["parent_checkpoint"], "checkpoint_sha256": plan["parent_checkpoint_sha256"]}}
    for name in ARMS:
        candidates[name] = {"checkpoint": plan["models"][name]["checkpoint"],
                            "checkpoint_sha256": record["models"][name]["checkpoint_sha256"]}
    for name, candidate in candidates.items():
        if sha256_file(candidate["checkpoint"]) != candidate["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed before evaluation: {name}")
        candidate["training_dataset_dir"] = plan["training_dataset_dir"]
    return candidates
