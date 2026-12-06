"""Physical water-plane supervision and independent coastline topology diagnostics.

Grid nodes at the water level count as dry land. Connected water reaching an
array edge is ocean. An enclosed four-connected component covering at least
256 square metres is a lake. Connectivity requires a completely observed map.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from PIL import Image, ImageDraw


MIN_LAKE_AREA_M2 = 256.
MIN_BAY_INSET_M = 32.
DEFAULT_WATER_TEMPERATURE_M = 8.
IGNORE_REGION = 255
WATER_TOPOLOGY_METRICS = (
    "land_fraction_target", "land_fraction_pred", "land_fraction_bias",
    "land_fraction_abs_error", "lake_recall", "lake_precision", "lake_mask_iou",
    "bay_ocean_recall",
)


def _grid(target_m, valid_mask, extent_m, water_level_m):
    target = np.asarray(target_m, dtype=np.float64).squeeze()
    valid = np.asarray(valid_mask).squeeze()
    if target.ndim != 2 or target.shape != valid.shape or min(target.shape) < 2:
        raise ValueError("Expected matching 2D height and valid grids")
    if not np.all((valid == 0) | (valid == 1)):
        raise ValueError("valid_mask must be binary")
    valid = valid.astype(bool)
    if not np.isfinite(target[valid]).all():
        raise ValueError("Nonfinite valid target heights")
    if isinstance(extent_m, (bool, np.bool_)) or not math.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Physical extent must be finite and positive")
    if water_level_m is not None and (isinstance(water_level_m, (bool, np.bool_)) or not math.isfinite(water_level_m)):
        raise ValueError("Water level must be finite or None")
    return target, valid, (extent_m / (target.shape[0]-1), extent_m / (target.shape[1]-1))


def _components(wet, node_area):
    labels, count = ndimage.label(wet)
    edge_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    ocean_labels = np.zeros(count + 1, dtype=bool)
    ocean_labels[edge_ids] = True
    ocean_labels[0] = False
    area = np.bincount(labels.ravel(), minlength=count+1) * node_area
    lakes = (~ocean_labels) & (area >= MIN_LAKE_AREA_M2)
    lakes[0] = False
    dense_ids = np.cumsum(lakes) * lakes
    return ocean_labels[labels], dense_ids[labels]


def water_region_labels(target_m, valid_mask, *, extent_m, water_level_m):
    """Return land=0, ordinary water=1, lake=2, or ignore=255 per grid node."""
    h, valid, spacing = _grid(target_m, valid_mask, extent_m, water_level_m)
    groups = np.full(h.shape, IGNORE_REGION, dtype=np.uint8)
    if water_level_m is not None:
        wet = valid & (h < water_level_m)
        groups[valid] = wet[valid].astype(np.uint8)
        if valid.all():
            _, lakes = _components(wet, spacing[0] * spacing[1])
            groups[lakes > 0] = 2
    return groups


def _land_hull(land):
    labels, count = ndimage.label(land, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return np.zeros_like(land)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    component = labels == largest
    ys, xs = np.nonzero(component & ~ndimage.binary_erosion(component))
    if len(xs) < 3:
        return component
    points = np.column_stack((xs, ys))
    try:
        vertices = points[ConvexHull(points).vertices]
    except QhullError:
        return component  # collinear coastline
    image = Image.new("L", (land.shape[1], land.shape[0]))
    ImageDraw.Draw(image).polygon([tuple(p) for p in vertices.tolist()], fill=1)
    return np.asarray(image, dtype=bool)


def _lake_scores(truth, prediction):
    ntrue, npred = int(truth.max()), int(prediction.max())
    shared = (truth > 0) & (prediction > 0)
    # Sparse intersections avoid allocating an ntrue x npred matrix for a
    # predicted map dotted with many tiny ponds. IoU > .5 ensures uniqueness.
    pairs, intersection = np.unique(truth[shared] * (npred+1) + prediction[shared], return_counts=True)
    true_id, pred_id = np.divmod(pairs, npred + 1)
    union = np.bincount(truth.ravel())[true_id] + np.bincount(prediction.ravel())[pred_id] - intersection
    matched = int(np.count_nonzero(2 * intersection > union))
    return ntrue, npred, matched


def water_topology_metrics(prediction_m, target_m, valid_mask, *, extent_m, water_level_m):
    """Return signed land bias, instance lake scores and an ocean-connectivity proxy.

    Bay probes are labelled ocean nodes at least 32 m inside the convex hull
    of the largest eight-connected landmass. Recall measures how many retain
    a four-connected predicted path to the map boundary.
    """
    h, valid, spacing = _grid(target_m, valid_mask, extent_m, water_level_m)
    pred = np.asarray(prediction_m, dtype=np.float64).squeeze()
    if pred.shape != h.shape or not np.isfinite(pred[valid]).all():
        raise ValueError("Invalid matching prediction heights")
    result = dict.fromkeys(WATER_TOPOLOGY_METRICS)
    result.update(lake_target_count=None, lake_pred_count=None, lake_matched_count=None,
                  bay_target_nodes=None, topology_status="unknown_water_level")
    if water_level_m is None:
        return result
    if not valid.any():
        result["topology_status"] = "no_valid_pixels"
        return result
    land, predicted_land = h >= water_level_m, pred >= water_level_m
    actual_area, predicted_area = float(land[valid].mean()), float(predicted_land[valid].mean())
    bias = predicted_area - actual_area
    result.update(land_fraction_target=actual_area, land_fraction_pred=predicted_area,
                  land_fraction_bias=bias, land_fraction_abs_error=abs(bias))
    if not valid.all():
        result["topology_status"] = "partial_valid_mask"
        return result
    water, lakes = _components(~land, spacing[0]*spacing[1])
    predicted_water, predicted_lakes = _components(~predicted_land, spacing[0]*spacing[1])
    ntrue, npred, matched = _lake_scores(lakes, predicted_lakes)
    true_mask, pred_mask = lakes > 0, predicted_lakes > 0
    union = true_mask | pred_mask
    hull = _land_hull(land)
    probe = np.zeros_like(hull)
    if hull.any() and water.any():
        boundary = hull & ~ndimage.binary_erosion(hull, structure=np.ones((3, 3), dtype=bool))
        inset = ndimage.distance_transform_edt(~boundary, sampling=spacing)
        probe = water & hull & (inset >= MIN_BAY_INSET_M)
    result.update(topology_status="measured", lake_target_count=ntrue, lake_pred_count=npred,
                  lake_matched_count=matched, lake_recall=matched/ntrue if ntrue else None,
                  lake_precision=matched/npred if npred else None,
                  lake_mask_iou=float((true_mask & pred_mask).sum()/union.sum()) if union.any() else None,
                  bay_target_nodes=int(probe.sum()),
                  bay_ocean_recall=float(predicted_water[probe].mean()) if probe.any() else None)
    return result


def water_region_loss(prediction, target_m, groups, levels_m, normalization, *, temperature_m=DEFAULT_WATER_TEMPERATURE_M):
    """Soft water BCE in metric height space, balancing the present regions in each image."""
    import torch
    from torch.nn import functional as F
    if prediction.ndim != 4 or prediction.shape[1] != 1 or target_m.shape != prediction.shape or groups.shape != prediction.shape:
        raise ValueError("Water loss requires matching [B,1,H,W] tensors")
    if not math.isfinite(temperature_m) or temperature_m <= 0:
        raise ValueError("Temperature must be positive and finite")
    levels = levels_m.to(device=prediction.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    if len(levels) != len(prediction):
        raise ValueError("Water loss requires a separate level for each image")
    groups = groups.to(prediction.device)
    valid = (groups != IGNORE_REGION) & torch.isfinite(levels)
    levels = torch.nan_to_num(levels)
    physical = torch.where(valid, prediction.float(), 0.) * normalization["std_m"] + normalization["mean_m"]
    target = torch.where(valid, target_m.to(device=prediction.device, dtype=torch.float32), 0.)
    losses = F.binary_cross_entropy_with_logits((levels-physical) / temperature_m,
        torch.sigmoid((levels-target) / temperature_m), reduction="none")
    means, present = [], []
    for group in (0, 1, 2):
        mask = (groups == group) & valid
        count = mask.flatten(1).sum(1)
        means.append(torch.where(mask, losses, 0.).flatten(1).sum(1) / count.clamp_min(1))
        present.append(count > 0)
    return (torch.stack(means).sum(0) / torch.stack(present).sum(0).clamp_min(1)).mean()
