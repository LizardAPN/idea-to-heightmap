"""Deterministic CPU perspective renderer for smoke tests and data ablations.

This is an explicit low-detail synthetic renderer, not a replacement for Unity
production images. Ray/heightfield intersections supply real optical-Z depth
and terrain visibility; styles change appearance without changing geometry.
No trees or external assets are silently introduced.
"""
from __future__ import annotations

import numpy as np

from .geometry import grid_world, pixel_rays, project_points, sample_height

STYLES = ("natural", "toon", "clay")
SUPPORTED_STYLES = (*STYLES, "screenprint")


def screenprint_rgb(rgb):
    """Four inks with a 4×4 ordered screen applied only to natural RGB."""
    palette = np.array([[17, 35, 51], [35, 77, 85], [168, 159, 100], [243, 223, 183]], dtype=np.uint8)
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
    luma = np.asarray(rgb, dtype=np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)
    levels = luma * (3. / 255.)
    rr, cc = np.indices(levels.shape)
    thresholds = (bayer[rr % 4, cc % 4] + .5) / 16.
    index = np.floor(levels) + ((levels % 1) > thresholds)
    return palette[index.astype(np.int32).clip(0, 3)]


def _intersect(height: np.ndarray, extent: float, origin: np.ndarray,
               directions: np.ndarray, near: float, far: float) -> np.ndarray:
    """First bilinear-heightfield intersection by bounded marching+bisection."""
    original_shape = directions.shape[:-1]
    rays = directions.reshape(-1, 3)
    lo = np.full(len(rays), near, dtype=np.float64)
    hi = np.full(len(rays), far, dtype=np.float64)
    bounds = ((-extent/2, extent/2), (float(height.min())-1e-4, float(height.max())+1e-4),
              (-extent/2, extent/2))
    for axis, (lower, upper) in enumerate(bounds):
        d = rays[:, axis]
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1., d)
        a, b = (lower-origin[axis])/safe, (upper-origin[axis])/safe
        axis_lo, axis_hi = np.minimum(a, b), np.maximum(a, b)
        axis_lo[parallel], axis_hi[parallel] = -np.inf, np.inf
        outside_parallel = parallel & ((origin[axis] < lower) | (origin[axis] > upper))
        axis_hi[outside_parallel] = -np.inf
        lo, hi = np.maximum(lo, axis_lo), np.minimum(hi, axis_hi)
    valid = hi >= lo
    result = np.full(len(rays), np.nan, dtype=np.float64)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return result.reshape(original_shape).astype(np.float32)
    a, b, d = lo[ids], hi[ids], rays[ids]
    previous_t = a.copy()
    previous_above = np.zeros(len(ids), dtype=bool)
    steps = max(64, 3*max(height.shape))
    active = np.ones(len(ids), dtype=bool)
    lower_t = np.zeros(len(ids), dtype=np.float64)
    upper_t = np.zeros(len(ids), dtype=np.float64)
    for step in range(steps+1):
        local = np.flatnonzero(active)
        if not len(local):
            break
        t = a[local] + (b[local]-a[local])*(step/steps)
        points = origin + d[local]*t[:, None]
        # Numerical error at slab boundaries must not erase edge samples.
        xx = np.clip(points[:, 0], -extent/2, extent/2)
        zz = np.clip(points[:, 2], -extent/2, extent/2)
        residual = points[:, 1] - sample_height(height, xx, zz, extent)
        # Entering the bounded X/Z tile below an edge is not an intersection
        # with the height surface: Terrain has no implicit vertical side walls.
        hit = np.isfinite(residual) & (residual <= 1e-7) & (previous_above[local] | (np.abs(residual) <= 1e-7))
        hit_local = local[hit]
        lower_t[hit_local] = previous_t[hit_local]
        upper_t[hit_local] = t[hit]
        active[hit_local] = False
        previous_t[local[~hit]] = t[~hit]
        previous_above[local[~hit]] = residual[~hit] > 1e-7
    found = np.flatnonzero(~active)
    if len(found):
        left, right = lower_t[found], upper_t[found]
        for _ in range(16):
            mid = (left+right)*.5
            p = origin+d[found]*mid[:, None]
            hh = sample_height(height, np.clip(p[:, 0], -extent/2, extent/2),
                               np.clip(p[:, 2], -extent/2, extent/2), extent)
            above = p[:, 1] > hh
            left = np.where(above, mid, left)
            right = np.where(above, right, mid)
        result[ids[found]] = (left+right)*.5
    return result.reshape(original_shape).astype(np.float32)


def _ground_colors(height, extent, points, style, seed):
    rng = np.random.default_rng(seed)
    spacing = extent/(height.shape[0]-1)
    dy_drow, dy_dx = np.gradient(height, spacing, spacing)
    dy_dz = -dy_drow
    slope_x = sample_height(dy_dx, points[..., 0], points[..., 2], extent)
    slope_z = sample_height(dy_dz, points[..., 0], points[..., 2], extent)
    normals = np.stack([-slope_x, np.ones_like(slope_x), -slope_z], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    light = np.array([rng.uniform(-.9, .9), rng.uniform(.65, 1.3), rng.uniform(-.9, .9)])
    light /= np.linalg.norm(light)
    illumination = .32+.68*np.maximum(0, normals@light)
    slope = np.sqrt(slope_x**2+slope_z**2)
    elevation = points[..., 1]
    if style == "clay":
        color = np.broadcast_to(np.array([.66, .53, .39]), (*elevation.shape, 3)).copy()
    else:
        grass = np.array([.25, .39, .20]) if style == "natural" else np.array([.29, .60, .28])
        rock = np.array([.40, .41, .43]) if style == "natural" else np.array([.48, .40, .58])
        sand = np.array([.68, .61, .43]) if style == "natural" else np.array([.89, .72, .43])
        color = np.broadcast_to(grass, (*elevation.shape, 3)).copy()
        rough = np.clip((slope-.40)/1.2, 0, 1)[..., None]
        color = color*(1-rough)+rock*rough
        coast = np.clip(1-elevation/(extent*.025), 0, 1)[..., None]
        color = color*(1-coast)+sand*coast
        if style == "toon":
            illumination = np.floor(illumination*4)/4+.07
        else:
            texture = np.sin(points[..., 0]*.083)*np.cos(points[..., 2]*.071)
            color *= (1+.045*texture)[..., None]
    color *= illumination[..., None]
    return np.clip(color, 0, 1)


def render_heightfield(height_m: np.ndarray, extent_m: float, camera: dict, *,
                       style: str = "natural", seed: int = 0,
                       water_level_m: float | None = None,
                       visibility_candidates_only: bool = False) -> dict[str, np.ndarray]:
    """Render RGB plus independent ground/scene depth and exact-node visibility.

    The scalar water plane is opaque and extends beyond the bounded terrain.
    Ground below water is intentionally not marked visible. Unknown depth is
    NaN; RGB is uint8 HWC. All map masks use the height array's orientation.
    """
    if style == "screenprint":
        source = render_heightfield(height_m, extent_m, camera, style="natural", seed=seed,
                                    water_level_m=water_level_m, visibility_candidates_only=visibility_candidates_only)
        return {**source, "rgb": screenprint_rgb(source["rgb"])}
    height = np.asarray(height_m, dtype=np.float64)
    if height.ndim != 2 or height.shape[0] != height.shape[1] or min(height.shape) < 3:
        raise ValueError("Expected square height grid >=3")
    if not np.isfinite(height).all() or extent_m <= 0:
        raise ValueError("Renderer requires finite terrain and positive extent")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if water_level_m is not None and not np.isfinite(water_level_m):
        raise ValueError("water_level_m must be finite or None")
    origin, rays = pixel_rays(camera)
    near, far = float(camera.get("near_m", .01)), float(camera.get("far_m", extent_m*8))
    depth = _intersect(height, extent_m, origin, rays, near, far)
    hit = np.isfinite(depth)
    points = origin+rays*np.where(hit, depth, 0)[..., None]
    points[..., 0] = np.clip(points[..., 0], -extent_m/2, extent_m/2)
    points[..., 2] = np.clip(points[..., 2], -extent_m/2, extent_m/2)
    h, w = depth.shape
    vertical = np.linspace(0, 1, h)[:, None, None]
    top, bottom = np.array([.33, .56, .78]), np.array([.74, .83, .87])
    sky = top[None, None, :]*(1-vertical)+bottom[None, None, :]*vertical
    rgb = np.broadcast_to(sky, (h, w, 3)).copy()
    ground_rgb = _ground_colors(height, extent_m, points, style, seed)
    rgb[hit] = ground_rgb[hit]
    image_water = np.zeros((h, w), dtype=bool)
    scene_depth = depth.copy()
    map_water = np.zeros_like(height, dtype=bool)
    if water_level_m is not None:
        map_water = height < water_level_m
        denom = rays[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            water_t = (water_level_m-origin[1])/denom
        image_water = (water_t > near) & (water_t < far) & ((~hit) | (water_t < depth))
        scene_depth[image_water] = water_t[image_water]
        water_pos = origin+rays*np.where(image_water, water_t, 0)[..., None]
        water_color = np.array([.10, .30, .39]) if style == "natural" else np.array([.14, .49, .68])
        if style == "clay":
            water_color = np.array([.30, .40, .46])
        shimmer = .025*np.sin(water_pos[..., 0]*.018+water_pos[..., 2]*.011)
        rgb[image_water] = np.clip(water_color+shimmer[image_water, None], 0, 1)
    image_ground = hit & ~image_water
    # Test visibility at actual target nodes, independently of RGB resolution.
    nodes = grid_world(height, extent_m)
    uv, node_z = project_points(nodes, camera)
    in_frame = ((uv[..., 0] >= 0) & (uv[..., 0] <= w-1) &
                (uv[..., 1] >= 0) & (uv[..., 1] <= h-1) & (node_z > near) & (node_z < far))
    node_rays = (nodes-origin)/np.where(node_z != 0, node_z, 1)[..., None]
    if visibility_candidates_only:
        # A water-covered/out-of-frame node is definitively invisible. Avoid
        # its redundant raycast while retaining all optical ground depths.
        candidates = in_frame & ~map_water
        first_depth = np.full(height.shape, np.nan, dtype=np.float32)
        first_depth[candidates] = _intersect(height, extent_m, origin, node_rays[candidates], near, far)
    else:
        first_depth = _intersect(height, extent_m, origin, node_rays, near, far)
    tolerance = max(1e-3, extent_m/(height.shape[0]-1)*.02)
    visible = in_frame & np.isfinite(first_depth) & (np.abs(first_depth-node_z) <= tolerance) & ~map_water
    return {"rgb": np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8),
            "terrain_depth": depth, "scene_depth": scene_depth,
            "visible_mask": visible, "water_mask": map_water,
            "image_water_mask": image_water, "image_ground_mask": image_ground}


def render_heightfield_styles(height_m, extent_m, camera, *, style_seeds, water_level_m=None):
    """Render one geometric view once, then recolour its appearance variants.

    This explicit opt-in path leaves the legacy renderer unchanged. Depth,
    node visibility and opaque-water labels are shared only within this call,
    whose camera and terrain are fixed. No persisted or externally supplied
    geometry cache can accidentally be applied to another heightfield.
    """
    style_seeds = dict(style_seeds)
    if "screenprint" in style_seeds:
        seed = style_seeds["screenprint"]
        if "natural" in style_seeds and style_seeds["natural"] != seed:
            raise ValueError("Natural and screenprint must share their lighting seed")
        base_seeds = {s: v for s, v in style_seeds.items() if s != "screenprint"}
        base_seeds["natural"] = seed
        source = render_heightfield_styles(height_m, extent_m, camera, style_seeds=base_seeds, water_level_m=water_level_m)
        source["screenprint"] = {**source["natural"], "rgb": screenprint_rgb(source["natural"]["rgb"])}
        return {s: source[s] for s in style_seeds}
    if not style_seeds or any(style not in STYLES for style in style_seeds):
        raise ValueError(f"style_seeds must map supported styles {STYLES} to seeds")
    first_style = next(iter(style_seeds))
    first = render_heightfield(height_m, extent_m, camera, style=first_style,
                               seed=style_seeds[first_style], water_level_m=water_level_m,
                               visibility_candidates_only=True)
    results = {first_style: first}
    if len(style_seeds) == 1:
        return results
    height = np.asarray(height_m, dtype=np.float64)
    origin, rays = pixel_rays(camera)
    depth = first["terrain_depth"]
    hit = np.isfinite(depth)
    points = origin+rays*np.where(hit, depth, 0)[..., None]
    points[..., 0] = np.clip(points[..., 0], -extent_m/2, extent_m/2)
    points[..., 2] = np.clip(points[..., 2], -extent_m/2, extent_m/2)
    h, w = depth.shape
    vertical = np.linspace(0, 1, h)[:, None, None]
    top, bottom = np.array([.33, .56, .78]), np.array([.74, .83, .87])
    sky = top[None, None, :]*(1-vertical)+bottom[None, None, :]*vertical
    for style, seed in style_seeds.items():
        if style == first_style:
            continue
        rgb = np.broadcast_to(sky, (h, w, 3)).copy()
        ground_rgb = _ground_colors(height, extent_m, points, style, seed)
        rgb[hit] = ground_rgb[hit]
        if water_level_m is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                water_t = (water_level_m-origin[1])/rays[..., 1]
            image_water = first["image_water_mask"]
            water_pos = origin+rays*np.where(image_water, water_t, 0)[..., None]
            water_color = np.array([.10, .30, .39]) if style == "natural" else np.array([.14, .49, .68])
            if style == "clay":
                water_color = np.array([.30, .40, .46])
            shimmer = .025*np.sin(water_pos[..., 0]*.018+water_pos[..., 2]*.011)
            rgb[image_water] = np.clip(water_color+shimmer[image_water, None], 0, 1)
        results[style] = {**first, "rgb": np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8)}
    return results
