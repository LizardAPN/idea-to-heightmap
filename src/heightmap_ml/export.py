"""Height arrays and unambiguous 16-bit Unity RAW metadata, in physical units."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom


def export_unity(height_m: np.ndarray, output: str | Path, *, resolution_m: float,
                 size: int | None = None, base_height_m: float | None = None,
                 terrain_height_m: float | None = None, allow_clipping: bool = False) -> dict:
    height = np.asarray(height_m, dtype=np.float32)
    if height.ndim != 2 or height.shape[0] != height.shape[1] or min(height.shape) < 2 or not np.isfinite(height).all():
        raise ValueError("Export requires a finite, square 2-D heightmap")
    if not math.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be positive")
    if size is None:
        size = 2 ** math.ceil(math.log2(height.shape[0] - 1)) + 1
    if not isinstance(size, int) or size < 33 or size > 4097 or (size - 1) & (size - 2):
        raise ValueError("Unity RAW size must be 2^n+1 in [33,4097]")
    sampled = zoom(height, (size / height.shape[0], size / height.shape[1]), order=1)
    base = float(math.floor(float(height.min()))) if base_height_m is None else float(base_height_m)
    span = max(1.0, float(math.ceil(float(height.max()))) - base) if terrain_height_m is None else float(terrain_height_m)
    if not np.isfinite([base, span]).all() or span <= 0:
        raise ValueError("Invalid vertical export range")
    normalized = (sampled.astype(np.float64) - base) / span
    clipped_fraction = float(np.mean((normalized < 0) | (normalized > 1)))
    if clipped_fraction and not allow_clipping:
        raise ValueError("Specified vertical range would clip heights; enlarge it or explicitly allow_clipping")
    # NumPy source row0=north. Unity heights[z,x] row0 is the south (z=0) edge.
    encoded = np.rint(np.flipud(np.clip(normalized, 0, 1)) * 65535).astype("<u2")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_path, metadata_path = output / "heightmap.raw", output / "unity.json"
    if raw_path.exists() or metadata_path.exists():
        raise FileExistsError("Unity output already exists; choose a new output directory")
    encoded.tofile(raw_path)
    sample_span = (height.shape[1] - 1) * resolution_m
    metadata = {
        "schema_version": 1, "raw_file": raw_path.name, "width": size, "height": size,
        "depth_bits": 16, "byte_order": "little-endian", "unity_byte_order": "Windows",
        "array_order": "row-major [z,x]; first raw row=south/z=0; source row0=north",
        "vertical_flip_already_applied": True, "unity_flip_vertically": False,
        "terrain_size_x_m": sample_span, "terrain_size_z_m": sample_span, "terrain_size_y_m": span,
        "terrain_position_y_m": base, "height_formula": "world_y = terrain_position_y_m + raw_uint16 / 65535 * terrain_size_y_m",
        "source_shape": list(height.shape), "source_resolution_m": resolution_m,
        "source_pixel_footprint_m": height.shape[1] * resolution_m,
        "sample_center_span_m": sample_span, "clipped_fraction": clipped_fraction,
        "quantization_step_m": span / 65535,
        "vertical_range_mode": "auto_per_map" if base_height_m is None and terrain_height_m is None else "explicit",
        "note": "Resampling adds vertices, not measured detail. Use the same explicit vertical range for a multi-tile world."
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def save_preview(height_m, path, resolution_m, title="Generated heightmap — metres"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    height = np.asarray(height_m)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    extent = (0, height.shape[1] * resolution_m, height.shape[0] * resolution_m, 0)
    image = axes[0].imshow(height, cmap="terrain", extent=extent)
    fig.colorbar(image, ax=axes[0], label="Height, m")
    axes[1].imshow(LightSource(azdeg=315, altdeg=45).hillshade(height, dx=resolution_m, dy=resolution_m), cmap="gray", extent=extent)
    for axis, name in zip(axes, ("Height", "Hillshade")):
        axis.set(title=name, xlabel="East, m", ylabel="South, m")
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)
