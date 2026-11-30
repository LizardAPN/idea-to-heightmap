"""Optional MoGe-2 cache and explicitly calibrated partial-heightmap adapter.

No model/package is downloaded on import. Camera pose/gravity, ground semantics
and metric calibration are EXPLICIT inputs: a MoGe valid mask is not a ground
mask and must never be presented as calibrated uncertainty.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageOps

from heightmap_data.download import sha256_file


def _prediction_arrays(output, image_shape) -> dict:
    arrays = {}
    for key in ("points", "depth", "intrinsics", "mask", "normal"):
        if key not in output or output[key] is None:
            continue
        value = output[key]
        value = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        arrays[key] = value.astype(bool if key == "mask" else np.float32)
    if not {"points", "depth", "intrinsics", "mask"}.issubset(arrays):
        raise ValueError("MoGe-2 output lacks required points/depth/intrinsics/mask")
    h, w = image_shape
    if arrays["points"].shape != (h, w, 3) or arrays["depth"].shape != (h, w) or arrays["mask"].shape != (h, w):
        raise ValueError("Unexpected MoGe image/geometry dimensions")
    if arrays["intrinsics"].shape != (3, 3) or not np.isfinite(arrays["intrinsics"]).all():
        raise ValueError("Invalid predicted camera intrinsics")
    valid = arrays["mask"] & np.isfinite(arrays["points"]).all(axis=-1)
    valid &= np.isfinite(arrays["depth"]) & (arrays["depth"] > 0)
    if not valid.any():
        raise ValueError("MoGe predicted no valid geometry")
    arrays["mask"] = valid
    arrays["points"][~valid] = np.nan
    arrays["depth"][~valid] = np.nan
    return arrays


def predict_moge(image_path: str | Path, cache_dir: str | Path, *,
                 checkpoint: str | Path = "Ruicheng/moge-2-vitl-normal", revision: str | None = None,
                 allow_download: bool = False, device: str = "auto", fov_x: float | None = None,
                 num_tokens: int = 1200, max_image_side: int = 768) -> dict:
    """Run/cached MoGe-2 on RGB and return arrays plus provenance metadata.

    An existing local model.pt or Hugging Face cache is usable offline. Remote
    downloads require ``allow_download=True``. The exact checkpoint bytes and
    model source file enter the cache identity even when a moving HF ref is used.
    The optional package must already be installed by the user.
    """
    try:
        import torch
        from moge.model.v2 import MoGeModel
    except ImportError as error:
        raise RuntimeError("Optional MoGe experiment requires the official MoGe package and PyTorch. "
                           "The image-only notebooks do not depend on it; see docs/UNITY_DATASET.md.") from error
    if not isinstance(num_tokens, int) or not 100 <= num_tokens <= 10000:
        raise ValueError("num_tokens must be an integer in [100,10000]")
    if not isinstance(max_image_side, int) or not 64 <= max_image_side <= 4096:
        raise ValueError("max_image_side must be in [64,4096]")
    if fov_x is not None and (not math.isfinite(fov_x) or not 5 < fov_x < 170):
        raise ValueError("Horizontal FOV must be finite and in (5,170) degrees")
    image_path, cache_dir = Path(image_path).resolve(), Path(cache_dir).resolve()
    weights = Path(checkpoint).expanduser()
    if not weights.is_file():
        if weights.is_absolute() or str(checkpoint).endswith((".pt", ".pth")):
            raise FileNotFoundError(f"Local MoGe checkpoint is missing: {weights}")
        try:
            from huggingface_hub import hf_hub_download
            weights = Path(hf_hub_download(str(checkpoint), filename="model.pt", revision=revision,
                                           local_files_only=not allow_download))
        except Exception as error:
            raise RuntimeError("MoGe weights are unavailable in the requested local/HF cache. "
                               "Provide model.pt or explicitly allow its download.") from error
    source_file = inspect.getsourcefile(MoGeModel)
    if not source_file:
        raise RuntimeError("Cannot fingerprint the installed MoGe implementation")
    request = {"schema_version": 1, "adapter": "moge2-explicit-pose-v1", "image_sha256": sha256_file(image_path),
               "checkpoint_sha256": sha256_file(weights), "model_source_sha256": sha256_file(Path(source_file)),
               "fov_x": fov_x, "num_tokens": num_tokens, "max_image_side": max_image_side}
    identity = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    npz_path, meta_path = cache_dir / (identity + ".npz"), cache_dir / (identity + ".json")
    if npz_path.exists() or meta_path.exists():
        if not npz_path.is_file() or not meta_path.is_file():
            raise ValueError("Incomplete MoGe cache entry; choose a clean cache directory")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("request") != request or sha256_file(npz_path) != metadata.get("sha256"):
            raise ValueError("MoGe cache provenance or checksum mismatch")
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = _prediction_arrays(dict(archive), tuple(metadata["image_shape"]))
        return {**arrays, "metadata": metadata, "cache_path": str(npz_path)}
    requested_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    selected = torch.device(requested_device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_size = image.size
        image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        rgb = np.array(image, dtype=np.float32) / 255
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(selected)
    model = MoGeModel.from_pretrained(str(weights)).to(selected).eval().requires_grad_(False)
    with torch.inference_mode():
        raw = model.infer(tensor, num_tokens=num_tokens, fov_x=fov_x, use_fp16=selected.type == "cuda")
    arrays = _prediction_arrays(raw, rgb.shape[:2])
    del raw, model, tensor
    cache_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=identity + ".", suffix=".npz", dir=cache_dir)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **arrays)
        metadata = {"request": request, "sha256": sha256_file(temporary),
                    "image_shape": list(rgb.shape[:2]), "original_image_size_wh": list(original_size),
                    "checkpoint_source": str(checkpoint), "revision_requested": revision,
                    "intrinsics_units": "normalized image coordinates", "depth_units": "predicted metres",
                    "point_coordinates": "opencv_x_right_y_down_z_forward",
                    "warning": "Predicted scale and mask are not calibrated ground truth or terrain segmentation"}
        os.replace(temporary, npz_path)
        meta_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    finally:
        if temporary.exists():
            temporary.unlink()
    return {**arrays, "metadata": metadata, "cache_path": str(npz_path)}


def build_geometry_condition(prediction: dict, *, camera_to_world: np.ndarray,
                             extent_m: float, height_size: int, normalization: dict,
                             pixel_ground_mask: np.ndarray, metric_scale: float = 1.0) -> np.ndarray:
    """Rasterize MoGe points to [normalized_height,presence] on a terrain grid.

    ``camera_to_world`` must be supplied/estimated without consulting the unknown
    target at deployment. On synthetic evaluation, ground-truth pose/mask make
    this an ORACLE-CAMERA ablation and must be labelled as such. No unknown cells
    are filled, and vegetation/water must be excluded in pixel_ground_mask.
    """
    points = np.asarray(prediction["points"], dtype=np.float64)
    valid = np.asarray(prediction["mask"], dtype=bool)
    ground = np.asarray(pixel_ground_mask, dtype=bool)
    pose = np.asarray(camera_to_world, dtype=np.float64)
    if points.ndim != 3 or points.shape[-1] != 3 or valid.shape != points.shape[:2] or ground.shape != valid.shape:
        raise ValueError("Point/valid/ground arrays must have the same image dimensions")
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Explicit finite camera_to_world[4,4] is required")
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("camera_to_world must have an orthonormal basis")
    if not np.isclose(np.linalg.det(pose[:3, :3]), -1, atol=1e-5):
        raise ValueError("Expected CV-down camera to Unity-up world basis (det=-1)")
    if not math.isfinite(metric_scale) or metric_scale <= 0 or not math.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Metric scale and extent must be finite and positive")
    if not isinstance(height_size, int) or height_size < 2:
        raise ValueError("height_size must be an integer >=2")
    mean, std = float(normalization["mean_m"]), float(normalization["std_m"])
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Invalid train-derived normalization")
    mask = valid & ground & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    world = (points[mask] * metric_scale) @ pose[:3, :3].T + pose[:3, 3]
    inside = (np.abs(world[:, 0]) <= extent_m / 2) & (np.abs(world[:, 2]) <= extent_m / 2)
    world = world[inside]
    row = np.rint((extent_m / 2 - world[:, 2]) / extent_m * (height_size - 1)).astype(np.int64)
    col = np.rint((world[:, 0] + extent_m / 2) / extent_m * (height_size - 1)).astype(np.int64)
    height = np.full((height_size, height_size), -np.inf, dtype=np.float32)
    np.maximum.at(height, (row, col), world[:, 1])
    present = np.isfinite(height)
    normalized = np.zeros_like(height)
    normalized[present] = (height[present] - mean) / std
    return np.stack([normalized, present.astype(np.float32)])


__all__ = ["predict_moge", "build_geometry_condition"]
