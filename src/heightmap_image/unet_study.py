"""Controlled UNet appearance experiments after the initial notebook workflow.

The existing UNet is a frozen comparison baseline. New runs start from the same
pretrained image encoder and seeded decoder initialization, NOT from that trained
checkpoint: this keeps the architecture, data, initialization and maximum epoch budget
fixed while changing appearance augmentation and the consistency regularizer.
Other families are neither loaded nor trained. No installation or download is
performed here; pretrained downloads require the explicit caller flag.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

from .config import apply_overrides, config_fingerprint, load_config
from .data import load_records, sha256_file
from .evaluation import write_json
from .workflow import find_project_root, load_workflow


PROTOCOL = "unet-appearance-study-v1"
VARIANTS = ("appearance", "appearance_consistency")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _name(value, field):
    if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value) is None:
        raise ValueError(f"{field} must be a simple alphanumeric name with optional '_' or '-'")
    return value


def validate_study_attempt(value):
    """Validate a short retry label without changing any training identity."""
    if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", value) is None:
        raise ValueError("attempt must have 1-32 ASCII letters/digits/'_'/'-' and start with a letter or digit")
    return value


def _inside(root, path):
    value = Path(path).expanduser()
    value = (value if value.is_absolute() else root / value).resolve()
    if not value.is_relative_to(root):
        raise ValueError(f"Study artifacts must remain inside the project: {value}")
    return value


def plan_unet_study(root=None, *, baseline_run="baseline", seed=42, tag="v1",
                    variants=VARIANTS, consistency_weight=.1, device="auto",
                    allow_model_download=False):
    """Read-only preflight; preserve the baseline's real model/training recipe.

    The starting run must be completed and belong to the active corpus. Inspecting
    this plan does not import Torch, mutate workflow selection, or begin training.
    A new tag is required when reusing a run name with changed semantics.
    """
    root = find_project_root(root).resolve()
    _name(baseline_run, "baseline_run")
    _name(tag, "tag")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    variants = tuple(variants)
    if not variants or len(set(variants)) != len(variants) or any(v not in VARIANTS for v in variants):
        raise ValueError(f"variants must be a nonempty unique subset of {VARIANTS}")
    workflow = load_workflow(root)
    key = f"unet_seed{seed}"
    baseline_path = workflow.get("checkpoint_sets", {}).get(baseline_run, {}).get(key)
    if not baseline_path:
        raise FileNotFoundError(f"No completed {key} in run '{baseline_run}'; finish notebook 04 first")
    baseline = _inside(root, baseline_path)
    if not baseline.is_file():
        raise FileNotFoundError(f"Baseline UNet checkpoint is missing: {baseline}")
    run_dir = baseline.parent.parent
    config = load_config(run_dir / "config.yaml")
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if config["family"] != "unet" or config["seed"] != seed or config["profile"] != workflow["profile"]:
        raise ValueError("Baseline configuration is not the requested UNet/seed/profile")
    if (not result.get("completed") or result.get("data_fingerprint") != workflow["dataset_fingerprint"]
            or result.get("config_fingerprint") != config_fingerprint(config)):
        raise ValueError("Baseline result is incomplete or belongs to another config/corpus")
    if config["data"]["augment"] or config["training"].get("style_consistency_weight", 0) != 0:
        raise ValueError("This controlled study needs a baseline without RGB augmentation or style consistency")
    if isinstance(allow_model_download, bool) is False:
        raise ValueError("allow_model_download must be a boolean")
    corpus = workflow["dataset_fingerprint"][:12]
    models = {"baseline": {"run_name": baseline_run, "checkpoint": str(baseline),
                            "checkpoint_sha256": sha256_file(baseline),
                            "config_fingerprint": config_fingerprint(config),
                            "config": copy.deepcopy(config)}}
    for variant in variants:
        run_name = f"unet_{variant}_{tag}"
        if run_name == baseline_run:
            raise ValueError("A study variant cannot overwrite its baseline run")
        output = root / "runs" / f"image_{workflow['profile']}" / corpus / run_name / key
        updated = copy.deepcopy(config)
        updated["output_dir"] = str(output)
        updated["data"]["root"] = workflow["dataset_dir"]
        updated = apply_overrides(updated, {
            "data": {"augment": True, "appearance_policy": "appearance_v1"},
            "training": {"device": device,
                         "style_consistency_weight": consistency_weight if variant == "appearance_consistency" else 0.},
            "encoder": {"allow_download": allow_model_download},
        })
        models[variant] = {"run_name": run_name, "checkpoint": str(output / "checkpoints/best.pt"),
                           "config_fingerprint": config_fingerprint(updated), "config": updated}
    request = {"protocol": PROTOCOL, "dataset_fingerprint": workflow["dataset_fingerprint"],
               "plan_fingerprint": workflow.get("plan_fingerprint"), "baseline_run": baseline_run,
               "baseline_checkpoint_sha256": models["baseline"]["checkpoint_sha256"],
               "config_fingerprints": {name: model["config_fingerprint"] for name, model in models.items()},
               "seed": seed, "tag": tag,
               "initialization": "same_seed_pretrained_encoder_and_fresh_decoder_not_baseline_finetune"}
    study_id = _digest(request)[:16]
    return {"schema_version": 1, "study_id": study_id, "request": request,
            "project_root": str(root), "profile": workflow["profile"],
            "dataset_dir": workflow["dataset_dir"], "models": models,
            "study_path": str(root / "runs/unet_studies" / workflow["profile"] / corpus / study_id / "study.json"),
            "report_dir": str(root / "reports/unet_studies" / workflow["profile"] / corpus / study_id),
            "reference_output_root": str(root / "outputs/unet_references" / workflow["profile"] / corpus / study_id),
            "note": "Same baseline recipe and maximum epoch budget; early stopping may change actual updates. "
                    "Validation decides among trained candidates; "
                    "external unlabelled references require human review. Active selection is unchanged."}


def _verify_plan(plan):
    root = find_project_root(plan["project_root"]).resolve()
    if plan.get("schema_version") != 1 or plan["request"].get("protocol") != PROTOCOL:
        raise ValueError("Unsupported UNet study protocol")
    if _digest(plan["request"])[:16] != plan["study_id"]:
        raise ValueError("Study request changed; rebuild the plan")
    workflow = load_workflow(root)
    if (workflow["dataset_fingerprint"] != plan["request"]["dataset_fingerprint"]
            or workflow.get("plan_fingerprint") != plan["request"].get("plan_fingerprint")):
        raise ValueError("The active corpus/plan changed; rebuild the UNet study")
    if plan["profile"] != workflow["profile"]:
        raise ValueError("Study profile differs from the active workflow")
    if set(plan["models"]) != set(plan["request"]["config_fingerprints"]) or "baseline" not in plan["models"]:
        raise ValueError("Study model roster changed after preflight")
    for name, model in plan["models"].items():
        config = model["config"]
        if config["family"] != "unet":
            raise ValueError("A UNet study cannot load or train another family")
        if (config_fingerprint(config) != plan["request"]["config_fingerprints"][name]
                or model["config_fingerprint"] != plan["request"]["config_fingerprints"][name]):
            raise ValueError("Study config changed; choose a new tag and rebuild the plan")
        checkpoint = _inside(root, model["checkpoint"])
        if name != "baseline":
            expected_run = f"unet_{name}_{plan['request']['tag']}"
            expected_output = root / "runs" / f"image_{plan['profile']}" / workflow["dataset_fingerprint"][:12] / expected_run / f"unet_seed{plan['request']['seed']}"
            if (name not in VARIANTS or model["run_name"] != expected_run
                    or checkpoint != expected_output / "checkpoints/best.pt"
                    or _inside(root, config["output_dir"]) != expected_output
                    or _inside(root, config["data"]["root"]) != Path(workflow["dataset_dir"]).resolve()):
                raise ValueError("Study training paths changed after preflight")
    baseline = plan["models"]["baseline"]
    if sha256_file(_inside(root, baseline["checkpoint"])) != plan["request"]["baseline_checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint bytes changed after preflight")
    for field in ("study_path", "report_dir", "reference_output_root", "dataset_dir"):
        _inside(root, plan[field])
    identity_path = Path(plan["profile"]) / workflow["dataset_fingerprint"][:12] / plan["study_id"]
    expected_paths = {"study_path": root / "runs/unet_studies" / identity_path / "study.json",
                      "report_dir": root / "reports/unet_studies" / identity_path,
                      "reference_output_root": root / "outputs/unet_references" / identity_path}
    if any(Path(plan[field]).resolve() != value for field, value in expected_paths.items()):
        raise ValueError("Study artifact paths changed after preflight")
    if Path(plan["dataset_dir"]).resolve() != Path(workflow["dataset_dir"]).resolve():
        raise ValueError("Study points to another dataset directory")
    return root


def train_unet_study(plan):
    """Train/reuse only the planned UNet variants, preserving active workflow."""
    _verify_plan(plan)
    path = Path(plan["study_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("request") != plan["request"]:
            raise FileExistsError("Study directory belongs to another experiment")
        for name, model in previous.get("models", {}).items():
            expected = model.get("checkpoint_sha256")
            checkpoint = Path(plan["models"][name]["checkpoint"])
            if expected and checkpoint.is_file() and sha256_file(checkpoint) != expected:
                raise ValueError(f"Previously recorded {name} checkpoint bytes changed")
    record = {"schema_version": 1, "study_id": plan["study_id"], "request": plan["request"],
              "status": "training", "models": {}, "note": plan["note"]}
    record["models"]["baseline"] = {k: v for k, v in plan["models"]["baseline"].items() if k != "config"}
    write_json(path, record)
    from .training import train_experiment
    for name, model in plan["models"].items():
        if name == "baseline":
            continue
        print(f"UNet study: {name} | {model['run_name']}", flush=True)
        config = copy.deepcopy(model["config"])
        last = Path(config["output_dir"]) / "checkpoints/last.pt"
        result = train_experiment(config, resume=last.is_file())
        if not result.get("completed"):
            raise RuntimeError(f"{name} has not completed; rerun to resume")
        checkpoint = Path(model["checkpoint"])
        record["models"][name] = {"run_name": model["run_name"], "checkpoint": str(checkpoint),
                                  "checkpoint_sha256": sha256_file(checkpoint),
                                  "config_fingerprint": model["config_fingerprint"], "result": result}
        write_json(path, record)
    record["status"] = "training_complete"
    write_json(path, record)
    return record


def study_checkpoints(plan):
    """Return existing UNet checkpoints only; never fall back to another model."""
    _verify_plan(plan)
    receipt_path = Path(plan["study_path"])
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None
    if receipt is not None and receipt.get("request") != plan["request"]:
        raise ValueError("Stored study request differs from the plan")
    result = {}
    for name, model in plan["models"].items():
        checkpoint = Path(model["checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{name} checkpoint is missing; run the study training cell")
        if name != "baseline":
            report = json.loads((checkpoint.parent.parent / "result.json").read_text(encoding="utf-8"))
            if (not report.get("completed") or report.get("config_fingerprint") != model["config_fingerprint"]
                    or report.get("data_fingerprint") != plan["request"]["dataset_fingerprint"]):
                raise ValueError(f"{name} checkpoint metadata belongs to another or incomplete experiment")
            expected = (receipt or {}).get("models", {}).get(name, {}).get("checkpoint_sha256")
            if expected is not None and sha256_file(checkpoint) != expected:
                raise ValueError(f"Previously recorded {name} checkpoint bytes changed")
        result[name] = str(checkpoint)
    return result


def reference_attempt_root(plan, *, attempt="v1"):
    """Choose a fresh reference-inference attempt without changing training runs.

    The root is ``<corpus>/<study_id>__<attempt>/``. The reference comparator
    adds its ordinary content-hashed comparison directory, preserving the
    collector's two-directory glob depth. Changing only ``REFERENCE_ATTEMPT``
    after an interruption leaves the partial artifacts and all trained models
    intact. This function does not create directories or mutate the plan.
    """
    attempt = validate_study_attempt(attempt)
    root = _verify_plan(plan)
    base = Path(plan["reference_output_root"])
    return _inside(root, base.with_name(f"{base.name}__{attempt}"))


def evaluate_unet_study(plan, *, device="auto", max_samples=None, diagnostic_samples=48,
                        seed=101, save_predictions=3, run_controls=True, run_domain=True,
                        attempt="v1"):
    """Full validation by default; no test-set selection or automatic activation.

    Controls and appearance shifts share an explicit camera/style-balanced subset.
    The primary score stays clean held-out height RMSE. Auxiliary tasks explain
    behaviour; they are not mixed into an opaque composite quality score.
    If evaluation was interrupted, change only ``EVALUATION_ATTEMPT`` to create
    new evaluation directories; old partial outputs and training runs are kept.
    An unchanged attempt reuses complete verified evaluation caches as before.
    """
    attempt = validate_study_attempt(attempt)
    from .evaluation import evaluate_experiment
    from .domain_eval import STYLE_TRANSFORMS, evaluate_style_domain
    from .unet_evaluation import (balanced_diagnostic_ids, summarize_unet_evaluation,
                                 evaluate_unet_controls)
    checkpoints = study_checkpoints(plan)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(diagnostic_samples) is not int or diagnostic_samples < 1:
        raise ValueError("diagnostic_samples must be a positive integer")
    if not isinstance(run_controls, bool) or not isinstance(run_domain, bool):
        raise ValueError("run_controls/run_domain must be booleans")
    rows = load_records(plan["dataset_dir"], "val")
    diagnostic_ids = balanced_diagnostic_ids(rows, max_samples=diagnostic_samples, seed=seed)
    request = {"protocol": PROTOCOL, "study_id": plan["study_id"], "split": "val", "seed": seed,
               "attempt": attempt,
               "max_samples": max_samples, "diagnostic_sample_ids": diagnostic_ids,
               "save_predictions": save_predictions, "run_controls": run_controls, "run_domain": run_domain,
               "checkpoint_hashes": {name: sha256_file(path) for name, path in checkpoints.items()}}
    evaluation_id = "unet_" + _digest(request)[:12]
    output = Path(plan["report_dir"]) / evaluation_id
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, checkpoint in checkpoints.items():
        run_output = Path(checkpoint).parent.parent / "evaluation" / evaluation_id
        report = evaluate_experiment(checkpoint, plan["dataset_dir"], split="val", device=device,
                                    max_samples=max_samples, seeds=(seed,), diagnostics=True,
                                    save_predictions=save_predictions, output_dir=run_output / "val")
        summary = summarize_unet_evaluation(report)
        write_json(output / f"{name}_breakdown.json", summary)
        controls, domains = None, {}
        if run_controls:
            controls = evaluate_unet_controls(checkpoint, plan["dataset_dir"], sample_ids=diagnostic_ids,
                                              output_dir=run_output / "controls_val", device=device, seed=seed)
        if run_domain:
            for style in STYLE_TRANSFORMS:
                domains[style] = evaluate_style_domain(checkpoint, plan["dataset_dir"], split="val",
                    style=style, max_samples=None, sample_ids=diagnostic_ids, save_previews=3,
                    output_dir=run_output / f"domain_val_{style}", seed=seed, device=device)
        results[name] = {"checkpoint": checkpoint, "metrics": report["metrics"],
                         "evaluation_report": str(run_output / "val/evaluation.json"),
                         "breakdown": summary, "conditioning": report.get("conditioning"),
                         "controls": controls, "domains": domains}
        write_json(output / "unet_study_evaluation.json", {
            "schema_version": 1, "status": "in_progress", "request": request, "models": results,
            "output_dir": str(output), "test_evaluated": False,
        })
    ranking = sorted(results, key=lambda name: results[name]["metrics"]["rmse_m"])
    final = {"schema_version": 1, "status": "complete", "request": request, "models": results,
             "ranking_by_clean_val_rmse": ranking, "best_by_clean_val_rmse": ranking[0],
             "output_dir": str(output), "test_evaluated": False, "active_selection_changed": False,
             "note": "Ranking describes clean validation only. Inspect controlled appearance shifts, "
                     "correct/mismatched RGB controls and external-reference geometry before adoption."}
    write_json(output / "unet_study_evaluation.json", final)
    return final


def plot_unet_study(report):
    """Compact comparison of clean errors and view/style groups; no new inference."""
    import matplotlib.pyplot as plt
    models = report["models"]
    names = list(models)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    colors = ["#45778c", "#a87543", "#609168"]
    values = [models[name]["metrics"]["rmse_m"] for name in names]
    bars = axes[0].bar(names, values, color=colors[:len(names)])
    axes[0].bar_label(bars, fmt="%.2f", padding=3)
    axes[0].set(title="Clean validation: одинаковый корпус", ylabel="Macro RMSE, м")
    axes[0].tick_params(axis="x", labelrotation=15)
    for name, color in zip(names, colors):
        domains = models[name]["domains"]
        if domains:
            labels = ["original"] + list(domains)
            first = next(iter(domains.values()))
            values = [first["baseline_metrics"]["rmse_m"]] + [d["altered_metrics"]["rmse_m"] for d in domains.values()]
            axes[1].plot(labels, values, marker="o", label=name, color=color)
    axes[1].set(title="Одинаковые validation RGB: внешний вид", ylabel="Macro RMSE, м")
    axes[1].tick_params(axis="x", labelrotation=20)
    if any(model["domains"] for model in models.values()):
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(.5, .5, "Appearance evaluation отключена", transform=axes[1].transAxes, ha="center")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    output = Path(report["output_dir"]) / "unet_comparison.png"
    fig.savefig(output, dpi=140)
    return fig
