"""Common metric units for all model families; no Torch dependency."""

from __future__ import annotations

import math
import numpy as np


def height_metrics(prediction_m, target_m, valid_mask, *, extent_m, visible_mask=None):
    prediction = np.asarray(prediction_m, dtype=np.float64).squeeze()
    target = np.asarray(target_m, dtype=np.float64).squeeze()
    valid = np.asarray(valid_mask, dtype=bool).squeeze()
    if prediction.shape != target.shape or valid.shape != target.shape or target.ndim != 2 or min(target.shape) < 2:
        raise ValueError("Metrics require matching 2D height and mask arrays")
    if not math.isfinite(extent_m) or extent_m <= 0 or not valid.any():
        raise ValueError("Metrics require a positive extent and at least one valid pixel")
    if not np.isfinite(prediction[valid]).all() or not np.isfinite(target[valid]).all():
        raise ValueError("Nonfinite valid height cannot be evaluated")
    difference = np.where(valid, prediction - target, 0.)
    result = {"mae_m": float(np.abs(difference[valid]).mean()),
              "rmse_m": float(np.sqrt(np.mean(np.square(difference[valid])))),
              "valid_pixels": int(valid.sum())}
    if visible_mask is not None:
        visible = np.asarray(visible_mask, dtype=bool).squeeze()
        if visible.shape != target.shape:
            raise ValueError("Visible mask shape mismatch")
        for name, mask in (("visible", valid & visible), ("hidden", valid & ~visible)):
            result[f"{name}_pixels"] = int(mask.sum())
            result[f"{name}_rmse_m"] = float(np.sqrt(np.mean(difference[mask] ** 2))) if mask.any() else None
    dx_valid = valid[:, 1:] & valid[:, :-1]
    dz_valid = valid[1:, :] & valid[:-1, :]
    spacing_x, spacing_z = extent_m / (target.shape[1] - 1), extent_m / (target.shape[0] - 1)
    ex = np.diff(difference, axis=1) / spacing_x
    ez = np.diff(difference, axis=0) / spacing_z
    pairs = int(dx_valid.sum() + dz_valid.sum())
    result["gradient_mae"] = float((np.abs(ex[dx_valid]).sum() + np.abs(ez[dz_valid]).sum()) / pairs) if pairs else None
    # Forward cell normals use three valid samples, never bridge nodata holes.
    normal_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    normals = []
    for height in (prediction, target):
        safe = np.where(valid, height, 0.)
        gx = (safe[:-1, 1:] - safe[:-1, :-1]) / spacing_x
        gz = (safe[1:, :-1] - safe[:-1, :-1]) / spacing_z
        normal = np.stack((-gx, np.ones_like(gx), gz), axis=-1)
        normals.append(normal / np.linalg.norm(normal, axis=-1, keepdims=True))
    dot = np.sum(normals[0] * normals[1], axis=-1).clip(-1, 1)
    result["normal_error_deg"] = float(np.degrees(np.arccos(dot[normal_valid])).mean()) if normal_valid.any() else None
    return result


def aggregate_by_terrain(rows):
    """Macro-average: equal terrain weight, averaging view/seed errors inside it.

    In particular ``rmse_m`` is the mean of per-sample RMSEs, not the square
    root of a pooled pixel MSE. This explicit convention prevents terrains
    having more cameras/styles from dominating model selection.
    """
    if not rows:
        raise ValueError("No evaluation rows")
    if any(not isinstance(row.get("terrain_id"), str) or not row["terrain_id"] for row in rows):
        raise ValueError("Every metric row needs a nonempty terrain_id")
    metrics = ("mae_m", "rmse_m", "visible_rmse_m", "hidden_rmse_m", "gradient_mae", "normal_error_deg")
    result = {}
    for metric in metrics:
        groups = {}
        for row in rows:
            value = row.get(metric)
            if value is not None:
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Metric {metric} must be finite and nonnegative, or None")
                groups.setdefault(row["terrain_id"], []).append(value)
        means = [float(np.mean(values)) for values in groups.values()]
        result[metric] = float(np.mean(means)) if means else None
        result[f"{metric}_terrain_count"] = len(means)
    result["terrain_count"] = len({row["terrain_id"] for row in rows})
    result["sample_count"] = len(rows)
    result["aggregation"] = "macro mean of per-sample errors, equal terrain weight; RMSE is mean sample RMSE, not pooled pixel RMSE; no best-of-N selection"
    return result
