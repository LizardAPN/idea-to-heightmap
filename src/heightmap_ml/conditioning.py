"""Explicit top-down controls in metres; no photograph/depth-map conflation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import zoom


CONDITION_SCHEMA = "coarse-and-anchors/v1"
CHANNELS = ("coarse_height", "coarse_presence", "anchor_height", "anchor_mask")


def resize_weighted(values: np.ndarray, known: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    values, known = np.asarray(values, dtype=np.float32), np.asarray(known, dtype=bool)
    if values.ndim != 2 or known.shape != values.shape or not np.isfinite(values[known]).all():
        raise ValueError("Expected aligned 2-D finite known heights and masks")
    weights = zoom(known.astype(np.float32), (shape[0] / values.shape[0], shape[1] / values.shape[1]), order=1)
    numerator = zoom(np.where(known, values, 0), (shape[0] / values.shape[0], shape[1] / values.shape[1]), order=1)
    present = weights > 1e-6
    return np.where(present, numerator / np.maximum(weights, 1e-6), 0).astype(np.float32), present


def build_condition(height: np.ndarray, valid: np.ndarray, config: dict, rng: np.random.Generator, training: bool) -> np.ndarray:
    """Degrade the target into synthetic controls for a *conditional* benchmark.

    This is paired supervision, not an independently supplied user sketch. Real
    user controls require a separate generalization evaluation.
    """
    h, mask = np.asarray(height)[0], np.asarray(valid, dtype=bool)[0]
    factor = config["coarse_factor"]
    rows, cols = h.shape
    if rows % factor or cols % factor:
        raise ValueError("Patch dimensions must be divisible by conditioning.coarse_factor")
    blocks = np.where(mask, h, 0).reshape(rows // factor, factor, cols // factor, factor)
    counts = mask.reshape(rows // factor, factor, cols // factor, factor).sum((1, 3))
    coarse = blocks.sum((1, 3)) / np.maximum(counts, 1)
    coarse, presence = resize_weighted(coarse, counts > 0, h.shape)
    if training and rng.random() < config["coarse_dropout"]:
        coarse.fill(0)
        presence.fill(False)
    anchor_mask = np.zeros_like(mask)
    if not training or rng.random() >= config["anchor_dropout"]:
        candidates = np.flatnonzero(mask)
        count = min(config["anchor_count"], len(candidates))
        if count:
            anchor_mask.flat[rng.choice(candidates, count, replace=False)] = True
    anchors = np.where(anchor_mask, h, 0)
    return np.stack([coarse, presence, anchors, anchor_mask]).astype(np.float32)


def save_condition(path: str | Path, *, coarse_height_m: np.ndarray | None = None,
                   anchor_height_m: np.ndarray | None = None, anchor_mask: np.ndarray | None = None) -> Path:
    """Save user controls. NaN in coarse means unknown, not sea level.

    A coarse grid may be lower resolution; anchors must use the final H×W grid.
    No target height is needed. The checkpoint later supplies normalization.
    """
    values = {"schema": np.asarray(CONDITION_SCHEMA)}
    if coarse_height_m is not None:
        coarse = np.asarray(coarse_height_m, dtype=np.float32)
        if coarse.ndim != 2 or np.isinf(coarse).any():
            raise ValueError("coarse_height_m must be 2-D; use NaN for unknown")
        values["coarse_height_m"] = coarse
    if (anchor_height_m is None) != (anchor_mask is None):
        raise ValueError("Provide anchor_height_m and anchor_mask together")
    if anchor_height_m is not None:
        anchors, known = np.asarray(anchor_height_m, dtype=np.float32), np.asarray(anchor_mask, dtype=bool)
        if anchors.ndim != 2 or known.shape != anchors.shape or not np.isfinite(anchors[known]).all():
            raise ValueError("Invalid anchors")
        values["anchor_height_m"], values["anchor_mask"] = np.where(known, anchors, 0), known
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Condition path must end in .npz")
    if path.exists():
        raise FileExistsError(f"Condition already exists: {path}; choose a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    return path


def load_condition(path: str | Path | None, shape: tuple[int, int], normalization: dict) -> np.ndarray:
    condition = np.zeros((4, *shape), dtype=np.float32)
    if path is None:
        return condition
    mean, std = float(normalization["mean_m"]), float(normalization["std_m"])
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Invalid normalization")
    with np.load(path, allow_pickle=False) as source:
        if str(source["schema"].item()) != CONDITION_SCHEMA:
            raise ValueError("Unknown condition schema; use save_condition")
        if "coarse_height_m" in source:
            values = source["coarse_height_m"].astype(np.float32)
            if np.isinf(values).any():
                raise ValueError("Infinite coarse heights")
            normalized = (values - mean) / std
            coarse, mask = resize_weighted(normalized, np.isfinite(values), shape)
            condition[0], condition[1] = coarse, mask
        if ("anchor_height_m" in source) != ("anchor_mask" in source):
            raise ValueError("Incomplete anchors")
        if "anchor_height_m" in source:
            values, mask = source["anchor_height_m"].astype(np.float32), source["anchor_mask"].astype(bool)
            if values.shape != shape or mask.shape != shape or not np.isfinite(values[mask]).all():
                raise ValueError(f"Anchors must match checkpoint shape {shape}")
            condition[2], condition[3] = np.where(mask, (values - mean) / std, 0), mask
    return condition
