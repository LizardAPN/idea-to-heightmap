"""Held-out paired reconstruction metrics and stochastic diversity, in metres."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from heightmap_data.geo import slope_degrees
from .data import TerrainDataset, dataset_fingerprint
from .inference import predict
from .system import load_inference


def evaluate(checkpoint: Path, processed: Path, split="val", output: Path | None = None,
             max_samples: int | None = None, sampling_steps: int | None = None,
             samples_per_condition=1, seed=1000, guidance_scale=None, device="auto") -> dict:
    if split not in ("val", "test"):
        raise ValueError("Evaluation is explicitly val or test")
    if max_samples is not None and (not isinstance(max_samples, int) or max_samples < 1):
        raise ValueError("max_samples must be a positive integer")
    if not isinstance(samples_per_condition, int) or samples_per_condition < 1:
        raise ValueError("samples_per_condition must be a positive integer")
    system = load_inference(checkpoint, device)
    saved, config = system["checkpoint"], system["config"]
    if dataset_fingerprint(processed) != saved["data_fingerprint"]:
        raise ValueError("Evaluation requires the prepared dataset recorded in this checkpoint")
    dataset = TerrainDataset(processed, split, config["conditioning"], False, config["seed"])
    if config["family"] == "unet" and samples_per_condition != 1:
        raise ValueError("U-Net is deterministic; samples_per_condition must be 1")
    if output is None:
        output = Path(checkpoint).parent.parent / f"evaluation_{split}"
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation output is not empty: {output}")
    count = min(len(dataset), max_samples or len(dataset))
    rows, all_abs, all_sq, pixels = [], 0.0, 0.0, 0
    slope_abs, slope_count, anchor_abs, anchor_count = 0.0, 0, 0.0, 0
    coarse_sq, coarse_count, diversity_total = 0.0, 0, 0.0
    normalizer = saved["normalization"]
    for index in range(count):
        sample = dataset[index]
        target = sample["height_m"][0].numpy().astype(np.float64)
        valid = sample["valid_mask"][0].numpy().astype(bool)
        condition = sample["condition"].unsqueeze(0)
        reference_slope = slope_degrees(target, valid, dataset.resolution_m)
        predictions = []
        for draw in range(samples_per_condition):
            prediction = predict(system, condition, seed=seed + index * samples_per_condition + draw,
                                 sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0, 0].cpu().numpy()
            prediction = prediction.astype(np.float64) * normalizer["std_m"] + normalizer["mean_m"]
            predictions.append(prediction)
            difference = prediction[valid] - target[valid]
            n = int(valid.sum())
            all_abs += float(np.abs(difference).sum()); all_sq += float((difference ** 2).sum()); pixels += n
            predicted_slope = slope_degrees(prediction, valid, dataset.resolution_m)
            finite = valid & np.isfinite(reference_slope) & np.isfinite(predicted_slope)
            slope_error = np.abs(predicted_slope[finite] - reference_slope[finite])
            slope_abs += float(slope_error.sum()); slope_count += int(finite.sum())
            c = sample["condition"].numpy()
            anchors = c[3].astype(bool) & valid
            anchor_target = c[2] * normalizer["std_m"] + normalizer["mean_m"]
            anchor_error = np.abs(prediction[anchors] - anchor_target[anchors])
            anchor_abs += float(anchor_error.sum()); anchor_count += int(anchors.sum())
            factor = config["conditioning"]["coarse_factor"]
            h, w = prediction.shape
            predicted_coarse = prediction.reshape(h // factor, factor, w // factor, factor).mean((1, 3))
            target_coarse = target.reshape(h // factor, factor, w // factor, factor).mean((1, 3))
            coarse_error = predicted_coarse - target_coarse
            coarse_sq += float((coarse_error ** 2).sum()); coarse_count += coarse_error.size
            rows.append({"patch_id": sample["patch_id"], "draw": draw, "mae_m": float(np.abs(difference).mean()),
                         "rmse_m": float(np.sqrt((difference ** 2).mean())),
                         "slope_mae_deg": float(slope_error.mean()) if slope_error.size else None,
                         "anchor_mae_m": float(anchor_error.mean()) if anchor_error.size else None})
        if samples_per_condition > 1:
            diversity_total += float(np.std(np.stack(predictions), axis=0)[valid].mean())
    result = {
        "schema_version": 1, "family": config["family"], "checkpoint": str(Path(checkpoint).resolve()),
        "config_fingerprint": saved["config_fingerprint"],
        "conditioning_config": config["conditioning"],
        "evaluation_conditioning": {"coarse_factor": config["conditioning"]["coarse_factor"],
                                    "anchor_count": config["conditioning"]["anchor_count"],
                                    "seed": config["seed"], "dropout": False},
        "resolution_m": dataset.resolution_m, "vertical_datum": dataset.vertical_datum,
        "normalization": {"mean_m": normalizer["mean_m"], "std_m": normalizer["std_m"]},
        "data_fingerprint": saved["data_fingerprint"], "split": split, "patches_evaluated": count,
        "available_patches": len(dataset), "subset": count != len(dataset), "subset_rule": "manifest order, first max_samples",
        "samples_per_condition": samples_per_condition, "seed": seed,
        "sampling_steps": sampling_steps or config["diffusion"]["sampling_steps"],
        "guidance_scale": config["diffusion"]["guidance_scale"] if guidance_scale is None else guidance_scale,
        "mae_m": all_abs / pixels, "rmse_m": float(np.sqrt(all_sq / pixels)),
        "slope_mae_deg": slope_abs / slope_count if slope_count else None,
        "anchor_mae_m": anchor_abs / anchor_count if anchor_count else None,
        "coarse_rmse_m": float(np.sqrt(coarse_sq / coarse_count)),
        "conditional_sample_std_m": diversity_total / count if samples_per_condition > 1 else None,
        "conditioning": "Deterministic synthetic coarse/anchor controls derived from each held-out target.",
        "metrics_scope": "Pixel-weighted errors across all draws; no best-of-N selection, no hard anchor projection.",
        "limitations": "Paired error does not measure unconditional realism, island topology, hydrology, or generalization to photographs/user sketches.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return result
