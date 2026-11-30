"""Metric pinhole geometry shared by the CPU renderer and optional depth branch.

World coordinates follow Unity: X right, Y up, Z north. Height arrays have
row zero at north (+Z) and their last row at south (-Z). Camera coordinates
are optical X right, Y down, Z forward; depth is optical Z, never ray length.
The world/camera basis change is orthonormal but has determinant -1 because
these two coordinate conventions have different handedness.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import map_coordinates

CONVENTION = "opencv_x_right_y_down_z_forward__world_x_right_y_up_z_north"


def validate_camera(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    if camera.get("projection", "perspective") != "perspective":
        raise ValueError("Only pinhole perspective cameras are supported")
    k = np.asarray(camera["K"], dtype=np.float64)
    transform = np.asarray(camera["camera_to_world"], dtype=np.float64)
    if k.shape != (3, 3) or transform.shape != (4, 4):
        raise ValueError("Expected K[3,3] and camera_to_world[4,4]")
    if not np.isfinite(k).all() or not np.isfinite(transform).all():
        raise ValueError("Camera matrices must be finite")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], (0, 0, 1)):
        raise ValueError("Invalid pinhole intrinsics")
    if not np.allclose(transform[3], (0, 0, 0, 1)):
        raise ValueError("Invalid homogeneous camera transform")
    basis = transform[:3, :3]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5):
        raise ValueError("Camera basis must be orthonormal")
    if camera.get("convention", CONVENTION) != CONVENTION:
        raise ValueError("Convert camera conventions before using this module")
    if int(camera["width"]) < 2 or int(camera["height"]) < 2:
        raise ValueError("Camera image dimensions must be at least two")
    return k, transform


def make_camera(extent_m: float, image_size: int | tuple[int, int], *,
                elevation_deg: float = 35.0, distance_factor: float = 1.65,
                fov_deg: float = 50.0, target_height_m: float = 0.0) -> dict:
    """Camera south of the canonical map, looking toward its centre.

    ``image_size`` is an integer or (height, width). FOV is vertical. World
    coordinates are metres; the grid spans [-extent/2,+extent/2] on X and Z.
    """
    if isinstance(image_size, (int, np.integer)):
        height = width = int(image_size)
    else:
        height, width = map(int, image_size)
    if min(height, width) < 2 or not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Positive extent and image dimensions >=2 are required")
    if not (5 <= elevation_deg <= 85 and 10 <= fov_deg <= 100 and distance_factor > .5):
        raise ValueError("Unsupported camera elevation, FOV, or distance")
    angle = math.radians(elevation_deg)
    distance = float(extent_m) * distance_factor
    target = np.array([0., target_height_m, 0.])
    position = target + np.array([0., math.sin(angle), -math.cos(angle)]) * distance
    forward = (target - position) / distance
    right = np.cross(np.array([0., 1., 0.]), forward)
    right /= np.linalg.norm(right)
    down = np.cross(right, forward)
    transform = np.eye(4)
    transform[:3, :3] = np.stack([right, down, forward], axis=1)
    transform[:3, 3] = position
    focal = .5 * height / math.tan(math.radians(fov_deg) / 2)
    k = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
    return {"K": k.tolist(), "camera_to_world": transform.tolist(),
            "width": width, "height": height, "near_m": max(.01, extent_m*.001),
            "far_m": extent_m*8, "projection": "perspective", "convention": CONVENTION,
            "orientation": "camera_bottom", "elevation_deg": float(elevation_deg),
            "fov_deg": float(fov_deg), "target_height_m": float(target_height_m)}


def grid_world(height_m: np.ndarray, extent_m: float) -> np.ndarray:
    height = np.asarray(height_m, dtype=np.float64)
    if height.ndim != 2 or min(height.shape) < 2 or not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Expected 2D height grid and positive extent")
    z = np.linspace(extent_m/2, -extent_m/2, height.shape[0])
    x = np.linspace(-extent_m/2, extent_m/2, height.shape[1])
    xx, zz = np.meshgrid(x, z)
    return np.stack([xx, height, zz], axis=-1)


def project_points(points: np.ndarray, camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel (u,v) and optical-Z depth for world points [...,3]."""
    k, transform = validate_camera(camera)
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1:] != (3,):
        raise ValueError("World points must end in three coordinates")
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    homogeneous = local @ k.T
    z = local[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = homogeneous[..., :2] / homogeneous[..., 2:3]
    return uv, z


def pixel_rays(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return camera origin and world directions with camera optical Z=1."""
    k, transform = validate_camera(camera)
    vv, uu = np.indices((int(camera["height"]), int(camera["width"])), dtype=np.float64)
    pixels = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
    directions = (pixels @ np.linalg.inv(k).T) @ transform[:3, :3].T
    return transform[:3, 3].copy(), directions


def unproject_depth(depth: np.ndarray, camera: dict) -> np.ndarray:
    """Backproject optical-Z depth. Invalid/nonpositive pixels become NaN."""
    depth = np.asarray(depth, dtype=np.float64)
    origin, rays = pixel_rays(camera)
    if depth.shape != rays.shape[:2]:
        raise ValueError("Depth shape must match camera image size")
    points = origin + rays * depth[..., None]
    return np.where((np.isfinite(depth) & (depth > 0))[..., None], points, np.nan)


def sample_height(height_m: np.ndarray, x: np.ndarray, z: np.ndarray, extent_m: float) -> np.ndarray:
    """Bilinear node-centred height; points outside the square return NaN."""
    height = np.asarray(height_m, dtype=np.float64)
    row = (extent_m/2 - np.asarray(z)) / extent_m * (height.shape[0]-1)
    col = (np.asarray(x) + extent_m/2) / extent_m * (height.shape[1]-1)
    return map_coordinates(height, [row, col], order=1, mode="constant", cval=np.nan, prefilter=False)


def partial_heightmap(depth: np.ndarray, camera: dict, extent_m: float,
                      shape: int | tuple[int, int], pixel_valid: np.ndarray | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize measured visible points; unknown grid cells remain NaN.

    Multiple observations in a cell retain the highest surface, appropriate
    only after sky/vegetation/water have been excluded by ``pixel_valid``.
    This function does not infer gravity, metric scale, or unseen terrain.
    """
    if isinstance(shape, int):
        shape = (shape, shape)
    if min(shape) < 2 or not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Positive extent and grid dimensions >=2 are required")
    points = unproject_depth(depth, camera)
    keep = np.isfinite(points).all(axis=-1)
    if pixel_valid is not None:
        pixel_valid = np.asarray(pixel_valid, dtype=bool)
        if pixel_valid.shape != keep.shape:
            raise ValueError("pixel_valid must match the depth image")
        keep &= pixel_valid
    p = points[keep]
    inside = (np.abs(p[:, 0]) <= extent_m/2) & (np.abs(p[:, 2]) <= extent_m/2)
    p = p[inside]
    row = np.rint((extent_m/2-p[:, 2])/extent_m*(shape[0]-1)).astype(np.int64)
    col = np.rint((p[:, 0]+extent_m/2)/extent_m*(shape[1]-1)).astype(np.int64)
    result = np.full(shape, -np.inf, dtype=np.float32)
    np.maximum.at(result, (row, col), p[:, 1])
    valid = np.isfinite(result)
    result[~valid] = np.nan
    return result, valid


def resize_camera(camera: dict, new_size: tuple[int, int], scale: float,
                  offset_xy: tuple[int, int]) -> dict:
    """Update intrinsics after a pixel-centre-aware resize and letterbox."""
    k, _ = validate_camera(camera)
    k = k.copy()
    k[0, 0] *= scale
    k[1, 1] *= scale
    k[0, 2] = (k[0, 2]+.5)*scale-.5+offset_xy[0]
    k[1, 2] = (k[1, 2]+.5)*scale-.5+offset_xy[1]
    return {**camera, "K": k.tolist(), "height": int(new_size[0]), "width": int(new_size[1])}
