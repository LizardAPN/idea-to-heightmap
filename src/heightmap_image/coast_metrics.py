"""Water/land and shoreline metrics in metres, independent of PyTorch.

The water plane must be supplied by the labelled dataset. It is never inferred
from a prediction. Shoreline points are threshold crossings of valid adjacent
grid nodes, linearly interpolated in physical coordinates. Invalid holes and
the outer array border do not count as shoreline. Distances compare these
sampled crossings, not continuous polygon curves; evaluate candidates on one
fixed target grid and use the same physical tolerance. All land/water
boundaries count, including inland lakes; ocean connectivity is not inferred.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree


SHORELINE_METRICS = ("land_iou", "water_iou", "shoreline_mean_distance_m",
                     "shoreline_precision", "shoreline_recall", "shoreline_f1")


def _crossings(height, valid, water_level, extent):
    """Return unique [x,z] crossings between observed land and water nodes."""
    land = height >= water_level
    horizontal = valid[:, :-1] & valid[:, 1:] & (land[:, :-1] != land[:, 1:])
    vertical = valid[:-1, :] & valid[1:, :] & (land[:-1, :] != land[1:, :])
    rows, cols = np.nonzero(horizontal)
    amount = ((water_level - height[rows, cols]) /
              (height[rows, cols + 1] - height[rows, cols]))
    sx, sz = extent / (height.shape[1] - 1), extent / (height.shape[0] - 1)
    x_points = np.column_stack(((cols + amount) * sx, rows * sz))
    rows, cols = np.nonzero(vertical)
    amount = ((water_level - height[rows, cols]) /
              (height[rows + 1, cols] - height[rows, cols]))
    z_points = np.column_stack((cols * sx, (rows + amount) * sz))
    return np.unique(np.concatenate((x_points, z_points)), axis=0)


def shoreline_metrics(prediction_m, target_m, valid_mask, *, extent_m,
                      water_level_m, boundary_tolerance_m=16.0):
    """Measure a labelled water plane without inventing missing distances.

    Land is ``height >= water_level_m``; water is strictly below the plane.
    A class absent from both maps has undefined IoU (None). If exactly one map
    has a shoreline, its F1 is zero, its distance is undefined, and the status
    reports which boundary is missing. If neither has a shoreline, boundary
    metrics are None rather than a misleading perfect score. Unknown water
    levels or no valid pixels leave all six metrics undefined.
    """
    prediction = np.asarray(prediction_m, dtype=np.float64).squeeze()
    target = np.asarray(target_m, dtype=np.float64).squeeze()
    raw_mask = np.asarray(valid_mask).squeeze()
    if (prediction.shape != target.shape or raw_mask.shape != target.shape or
            target.ndim != 2 or min(target.shape) < 2):
        raise ValueError("Shoreline metrics require matching 2D heights and mask, with at least two nodes per side")
    if raw_mask.dtype != bool and (not np.isfinite(raw_mask).all() or
                                  np.any((raw_mask != 0) & (raw_mask != 1))):
        raise ValueError("valid_mask must be boolean or contain only zero and one")
    valid = raw_mask.astype(bool)
    if isinstance(extent_m, bool) or not math.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("extent_m must be finite and positive")
    if (isinstance(boundary_tolerance_m, bool) or not math.isfinite(boundary_tolerance_m)
            or boundary_tolerance_m < 0):
        raise ValueError("boundary_tolerance_m must be finite and nonnegative")
    if not np.isfinite(prediction[valid]).all() or not np.isfinite(target[valid]).all():
        raise ValueError("Nonfinite valid heights cannot be evaluated")
    result = {metric: None for metric in SHORELINE_METRICS}
    result.update(valid_pixels=int(valid.sum()), predicted_boundary_points=None,
                  target_boundary_points=None, shoreline_status="unknown_water_level",
                  water_level_m=None, boundary_tolerance_m=float(boundary_tolerance_m))
    if water_level_m is None:
        return result
    if isinstance(water_level_m, bool) or not math.isfinite(water_level_m):
        raise ValueError("water_level_m must be a known finite number or None")
    result["water_level_m"] = float(water_level_m)
    if not valid.any():
        result["shoreline_status"] = "no_valid_pixels"
        return result

    predicted_land, target_land = prediction >= water_level_m, target >= water_level_m
    for name, predicted_class, target_class in (
        ("land_iou", predicted_land, target_land),
        ("water_iou", ~predicted_land, ~target_land),
    ):
        union = valid & (predicted_class | target_class)
        intersection = valid & predicted_class & target_class
        result[name] = float(intersection.sum() / union.sum()) if union.any() else None

    predicted_points = _crossings(prediction, valid, float(water_level_m), float(extent_m))
    target_points = _crossings(target, valid, float(water_level_m), float(extent_m))
    npred, ntrue = len(predicted_points), len(target_points)
    result.update(predicted_boundary_points=npred, target_boundary_points=ntrue)
    if not npred or not ntrue:
        result["shoreline_status"] = ("no_boundary" if not npred and not ntrue else
                                      "missing_predicted_boundary" if not npred else "missing_target_boundary")
        if npred or ntrue:
            result["shoreline_precision"] = 0.0 if npred else None
            result["shoreline_recall"] = 0.0 if ntrue else None
            result["shoreline_f1"] = 0.0
        return result

    predicted_distances = cKDTree(target_points).query(predicted_points, k=1)[0]
    target_distances = cKDTree(predicted_points).query(target_points, k=1)[0]
    precision = float(np.mean(predicted_distances <= boundary_tolerance_m))
    recall = float(np.mean(target_distances <= boundary_tolerance_m))
    result.update(shoreline_status="measured",
                  shoreline_mean_distance_m=float((predicted_distances.mean() + target_distances.mean()) / 2),
                  shoreline_precision=precision, shoreline_recall=recall,
                  shoreline_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return result


def aggregate_shoreline_by_terrain(rows):
    """Equal-terrain macro means over defined values, with coverage per metric.

    Undefined cases are not silently treated as zero or one. Coverage and the
    status histogram must accompany a score, especially boundary distance: a
    completely missing predicted coast cannot produce a finite distance.
    """
    if not rows:
        raise ValueError("No shoreline evaluation rows")
    if any(not isinstance(row.get("terrain_id"), str) or not row["terrain_id"] for row in rows):
        raise ValueError("Every metric row needs a nonempty terrain_id")
    result = {}
    for metric in SHORELINE_METRICS:
        groups, count = {}, 0
        for row in rows:
            value = row.get(metric)
            if value is None or value == "":
                continue
            value = float(value)
            if not math.isfinite(value) or value < 0 or (metric != "shoreline_mean_distance_m" and value > 1):
                raise ValueError(f"Invalid shoreline metric {metric}")
            groups.setdefault(row["terrain_id"], []).append(value)
            count += 1
        means = [float(np.mean(values)) for values in groups.values()]
        result[metric] = float(np.mean(means)) if means else None
        result[f"{metric}_terrain_count"] = len(means)
        result[f"{metric}_sample_count"] = count
    statuses = {}
    for row in rows:
        status = str(row.get("shoreline_status", "unspecified"))
        statuses[status] = statuses.get(status, 0) + 1
    result.update(shoreline_status_counts=statuses,
                  terrain_count=len({row["terrain_id"] for row in rows}), sample_count=len(rows),
                  aggregation="macro mean of defined per-sample values, equal terrain weight; inspect coverage and missing-boundary statuses")
    return result
