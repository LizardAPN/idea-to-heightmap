"""Comparable held-out metrics and explicit conditioning diagnostics."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .data import ImageTerrainDataset, dataset_fingerprint, load_numpy_sample, sha256_file
from .metrics import aggregate_by_terrain, height_metrics


def write_json(path, value):
    """Atomic report write; metric inspection must not import Torch."""
    path = Path(path)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temp, path)


def resolve_sampling_request(config, sampling_steps=None, guidance_scale=None):
    """Record the actual inference settings, including configuration defaults.

    A regressor always makes one deterministic forward pass and has no CFG.
    Diffusion defaults must be resolved before request hashing/comparison.
    """
    if config["family"] == "unet":
        return 1, 1.
    steps = config["diffusion"]["sampling_steps"] if sampling_steps is None else sampling_steps
    guidance = config["diffusion"]["guidance_scale"] if guidance_scale is None else guidance_scale
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= config["diffusion"]["timesteps"]:
        raise ValueError("sampling_steps must be an integer within the noise schedule")
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or guidance < 0:
        raise ValueError("guidance_scale must be finite and nonnegative")
    if guidance != 1. and config["diffusion"]["cond_dropout"] <= 0:
        raise ValueError("Guidance requires training with condition dropout")
    return steps, float(guidance)


def verify_evaluation_cache(output_dir, report, request=None, *, checkpoint_path=None):
    """Verify numeric artifacts and return locators valid in the current checkout.

    Paths are presentation/runtime locators, not experimental identity. Moving
    the whole repository must not make a valid cached report point back to the
    machine on which it was created. The stored receipt remains untouched.
    """
    output = Path(output_dir).resolve()
    if request is not None and report.get("request") != request:
        raise FileExistsError("Evaluation directory belongs to another request; select another output_dir")
    files = report.get("files")
    previews = report.get("previews", [])
    expected = {"per_sample.csv"} | {row["prediction_path"] for row in previews}
    if not isinstance(files, dict) or set(files) != expected:
        raise ValueError("Cached evaluation has missing or inconsistent artifact hashes; recompute in a new directory")
    for relative, digest in files.items():
        path = (output/relative).resolve()
        if not isinstance(relative, str) or Path(relative).is_absolute() or not path.is_relative_to(output):
            raise ValueError("Cached evaluation path escapes output directory")
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Cached evaluation checksum mismatch: {relative}")
    with (output/"per_sample.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected_pairs = {(sample_id, str(seed)) for sample_id in report["request"]["sample_ids"]
                      for seed in report["request"]["seeds"]}
    actual_pairs = [(row.get("sample_id"), row.get("seed")) for row in rows]
    if len(actual_pairs) != len(expected_pairs) or set(actual_pairs) != expected_pairs:
        raise ValueError("Cached CSV sample/seed identities differ from the evaluation request")
    for row in previews:
        if row.get("sample_id") not in report["request"]["sample_ids"]:
            raise ValueError("Cached preview identity is not part of the evaluation")
        with np.load(output/row["prediction_path"], allow_pickle=False) as stored:
            prediction = stored["prediction_m"]
            if prediction.ndim != 2 or not np.isfinite(prediction).all():
                raise ValueError("Cached prediction has invalid shape or values")
            if stored["target_m"].shape != prediction.shape or stored["visible_mask"].shape != prediction.shape:
                raise ValueError("Cached prediction/target/mask shapes differ")
    result = copy.deepcopy(report)
    if "output_dir" in result or checkpoint_path is not None:
        result["output_dir"] = str(output)
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        expected_digest = report["request"].get("checkpoint_sha256")
        if expected_digest is not None and (not checkpoint.is_file() or sha256_file(checkpoint) != expected_digest):
            raise ValueError("Relocated checkpoint differs from the cached evaluation request")
        result["checkpoint"] = str(checkpoint)
    return result


def balanced_indices(rows, max_samples=None):
    """Visit each terrain before taking more styles/views from the same terrain."""
    if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1):
        raise ValueError("max_samples must be a positive integer or None")
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["terrain_id"], []).append(index)
    selected = []
    offset = 0
    while len(selected) < len(rows):
        for key in sorted(groups):
            if offset < len(groups[key]):
                selected.append(groups[key][offset])
                if max_samples is not None and len(selected) == max_samples:
                    return selected
        offset += 1
    return selected


def evaluate_experiment(checkpoint_path, dataset_dir=None, *, split="val", output_dir=None,
                        device="auto", max_samples=None, seeds=(101,), sampling_steps=None,
                        guidance_scale=None, diagnostics=True, save_predictions=6):
    """Report per-terrain errors; average seeds, never select a lucky best sample.

    ``val`` is intended for experiment selection. Only evaluate the selected run
    on ``test`` afterwards. Different-family validation losses are not compared.
    """
    from .inference import load_inference, sample_heightmaps
    if split not in ("val", "test"):
        raise ValueError("Evaluation requires a held-out split: val or test")
    if not isinstance(save_predictions, int) or isinstance(save_predictions, bool) or save_predictions < 0:
        raise ValueError("save_predictions must be a nonnegative integer")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in seeds):
        raise ValueError("Evaluation seeds must be distinct nonnegative integers")
    session = load_inference(checkpoint_path, device)
    config = session["config"]
    sampling_steps, guidance_scale = resolve_sampling_request(config, sampling_steps, guidance_scale)
    directory = Path(dataset_dir or config["data"]["root"]).resolve()
    fingerprint = dataset_fingerprint(directory)
    if fingerprint != session["checkpoint"]["data_fingerprint"]:
        raise ValueError("Dataset fingerprint differs from the training dataset; use an explicit external-domain analysis")
    dataset = ImageTerrainDataset(directory, split, image_size=config["data"]["image_size"], augment=False)
    if tuple(dataset.shape) != (config["data"]["height_size"],) * 2:
        raise ValueError("Evaluation target grid differs from training")
    indices = balanced_indices(dataset.rows, max_samples)
    if not indices:
        raise ValueError("Selected split has no samples")
    output = Path(output_dir or Path(checkpoint_path).parent.parent / f"evaluation_{split}").resolve()
    request = {"checkpoint_sha256": session["checkpoint_sha256"], "data_fingerprint": fingerprint,
               "split": split, "sample_ids": [dataset.rows[i]["sample_id"] for i in indices],
               "seeds": list(seeds), "sampling_steps": sampling_steps, "guidance_scale": guidance_scale,
               "diagnostics": bool(diagnostics), "save_predictions": int(save_predictions)}
    receipt = output / "evaluation.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        return verify_evaluation_cache(output, previous, request, checkpoint_path=session["checkpoint_path"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete evaluation exists; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    rows, previews = [], []
    elapsed = 0.
    for position, index in enumerate(indices):
        record = dataset.rows[index]
        sample = load_numpy_sample(directory, record, image_size=config["data"]["image_size"])
        for seed_index, seed in enumerate(seeds):
            import torch
            if session["device"].type == "cuda":
                torch.cuda.synchronize(session["device"])
            start = time.perf_counter()
            height = sample_heightmaps(session, sample["image"], sample["extent_m"], seed=seed,
                                      sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0]
            if session["device"].type == "cuda":
                torch.cuda.synchronize(session["device"])
            elapsed += time.perf_counter() - start
            row = {"sample_id": record["sample_id"], "terrain_id": record["terrain_id"],
                   "style_id": record["style_id"], "view_id": record["view_id"], "seed": seed}
            row.update(height_metrics(height, sample["height_m"], sample["valid_mask"],
                                      extent_m=float(sample["extent_m"]), visible_mask=sample["visible_mask"]))
            rows.append(row)
            if position < save_predictions and seed_index == 0:
                filename = f"prediction_{position:04d}.npz"
                np.savez_compressed(output / filename, prediction_m=height,
                                    target_m=sample["height_m"].squeeze(), image=sample["image"],
                                    visible_mask=sample["visible_mask"].squeeze(),
                                    extent_m=np.float32(sample["extent_m"]))
                previews.append({"sample_id": record["sample_id"], "prediction_path": filename})
    with (output / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = aggregate_by_terrain(rows)
    aggregate["sampling_seconds_per_image"] = elapsed / len(rows)
    diagnostics_result = conditioning_diagnostics(session, dataset, indices[:4], seed=seeds[0],
                    sampling_steps=sampling_steps, guidance_scale=guidance_scale) if diagnostics else None
    result = {"schema_version": 1, "request": request, "family": config["family"],
              "profile": config["profile"], "split": split, "metrics": aggregate,
              "conditioning": diagnostics_result, "previews": previews,
              "output_dir": str(output), "checkpoint": str(Path(checkpoint_path).resolve()),
              "note": "Smoke results measure pipeline wiring, not useful learned geometry. No best-of-N or test-based tuning."}
    result["files"] = {"per_sample.csv": sha256_file(output/"per_sample.csv")}
    result["files"].update({row["prediction_path"]: sha256_file(output/row["prediction_path"]) for row in previews})
    write_json(receipt, result)
    return result


def conditioning_diagnostics(session, dataset, indices, *, seed=101, sampling_steps=None, guidance_scale=None):
    """Fixed-noise image swaps and same-geometry style swaps; diagnostic, not pass/fail."""
    from .inference import sample_heightmaps
    image_effects, style_changes = [], []
    for index in indices:
        row = dataset.rows[index]
        sample = load_numpy_sample(dataset.directory if hasattr(dataset, "directory") else dataset.root,
                                   row, image_size=session["config"]["data"]["image_size"])
        original = sample_heightmaps(session, sample["image"], sample["extent_m"], seed=seed,
                                     sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0]
        different = next((i for i, candidate in enumerate(dataset.rows) if candidate["terrain_id"] != row["terrain_id"]), None)
        if different is not None:
            other = load_numpy_sample(dataset.root, dataset.rows[different],
                                      image_size=session["config"]["data"]["image_size"])
            swapped = sample_heightmaps(session, other["image"], sample["extent_m"], seed=seed,
                                        sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0]
            image_effects.append(float(np.mean(np.abs(original - swapped))))
        partner = dataset.style_partner(index) if hasattr(dataset, "style_partner") else None
        if partner is not None and (isinstance(partner, bool) or not isinstance(partner, (int, np.integer)) or not 0 <= partner < len(dataset.rows)):
            raise ValueError("style_partner must return a valid dataset index or None")
        if partner is not None and partner != index:
            other_row = dataset.rows[partner]
            if (other_row["terrain_id"], other_row["view_id"]) != (row["terrain_id"], row["view_id"]) or other_row["style_id"] == row["style_id"]:
                raise ValueError("A style partner must share exact terrain/camera and have another style")
            other = load_numpy_sample(dataset.root, other_row,
                                      image_size=session["config"]["data"]["image_size"])
            styled = sample_heightmaps(session, other["image"], sample["extent_m"], seed=seed,
                                       sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0]
            style_changes.append(float(np.mean(np.abs(original - styled))))
    return {"image_swap_mean_abs_change_m": float(np.mean(image_effects)) if image_effects else None,
            "image_swap_pairs": len(image_effects),
            "style_swap_mean_abs_change_m": float(np.mean(style_changes)) if style_changes else None,
            "style_swap_pairs": len(style_changes),
            "interpretation": "Image swaps should affect structure; style swaps should preserve it. Neither alone proves quality."}


def compare_experiments(reports, output_dir=None):
    """Build a leaderboard only from identical held-out samples and sampling budgets."""
    if not reports:
        raise ValueError("No evaluation reports supplied")
    for key in ("data_fingerprint", "split", "sample_ids", "seeds"):
        values = [json.dumps(report["request"].get(key), sort_keys=True) for report in reports]
        if len(set(values)) != 1:
            raise ValueError(f"Cannot rank incomparable evaluations: {key} differs")
    # A deterministic one-pass baseline remains comparable to iterative models;
    # competing diffusion runs must use identical resolved sampling budgets.
    diffusion_reports = [report for report in reports if report["family"] != "unet"]
    for key in ("sampling_steps", "guidance_scale"):
        values = [json.dumps(report["request"].get(key), sort_keys=True) for report in diffusion_reports]
        if any(report["request"].get(key) is None for report in diffusion_reports):
            raise ValueError(f"Resolved {key} is required for a fair diffusion comparison")
        if len(set(values)) > 1:
            raise ValueError(f"Cannot rank incomparable evaluations: {key} differs")
    rows = []
    for report in reports:
        row = {"family": report["family"], "profile": report["profile"], "checkpoint": report["checkpoint"],
               "sampling_steps": report["request"]["sampling_steps"],
               "guidance_scale": report["request"]["guidance_scale"]}
        row.update(report["metrics"])
        rows.append(row)
    rows.sort(key=lambda row: row["rmse_m"])
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "leaderboard.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(directory / "leaderboard.json", rows)
    return rows
