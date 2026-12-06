"""Stratified synthetic islands and paired changes of camera distance."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .geometry import grid_world, make_camera, project_points
from .terrain_shapes import LAYOUTS, descriptor_sha256, height_from_descriptor, island_descriptor

MIXED_RECIPE = "mixed_islands_v3"
PAIRED_CAMERA = "paired_distance_v1"
_FAMILIES = ("lake_cliffs", "ridges", "plateau", "island", "lake_cliffs", "canyon")


def land_range(value):
    if value is None:
        return (.22, .55)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (float, int)) for v in value)
            or not .1 <= value[0] < value[1] <= .65):
        raise ValueError("land_fraction_range must contain two ascending values within [0.1, 0.65]")
    return tuple(map(float, value))


def _cycle_shuffled(options, count, rng):
    indices = np.tile(np.arange(len(options)), count // len(options))
    remainder = rng.permutation(len(options))[:count % len(options)]
    return [options[i] for i in rng.permutation(np.concatenate((indices, remainder)))]


def _strata(assignments, seed, limits):
    plan = {}
    edges = np.linspace(*limits, 4)
    strata = [(base, b) for base in ("legacy", "islands_v2") for b in range(3)]
    for split_id, split in enumerate(("train", "val", "test")):
        indices = sorted(i for i, tag in assignments.items() if tag == split)
        rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, 901]))
        assigned = _cycle_shuffled(strata, len(indices), rng)
        for recipe in ("legacy", "islands_v2"):
            members = [(i, b) for i, (base, b) in zip(indices, assigned) if base == recipe]
            families = _cycle_shuffled(_FAMILIES, len(members), rng)
            layouts = _cycle_shuffled(LAYOUTS, len(members), rng)
            for (i, b), family, layout in zip(members, families, layouts):
                plan[i] = (recipe, family, layout, b, float(rng.uniform(edges[b], edges[b + 1])))
    return plan


def _scale_footprint(height, target):
    """Warp X/Z in a fixed world extent, leaving metric heights and the sea datum intact.

    Each half-axis maps its boundary and an interior land anchor to themselves.
    A bounded search chooses the warp with closest discrete land area.
    """
    size = height.shape[0]
    anchor = np.unravel_index(np.argmax(distance_transform_edt(height >= 0)), height.shape)
    nodes = np.arange(size, dtype=float)

    def coords(center, factor):
        span = np.where(nodes < center, max(center, 1), max(size-1-center, 1))
        u = (nodes-center) / span
        return center + span * u / (factor + (1.-factor) * np.abs(u))

    lo, hi = .08, 16.
    best, error, scale = height, abs(float((height >= 0).mean())-target), 1.
    for _ in range(16):
        factor = (lo * hi) ** .5
        rr, cc = np.meshgrid(coords(anchor[0], factor), coords(anchor[1], factor), indexing="ij")
        field = map_coordinates(height, [rr, cc], order=1, mode="nearest", prefilter=False)
        area = float((field >= 0).mean())
        if abs(area-target) < error:
            best, error, scale = field, abs(area-target), factor
        if area < target:
            lo = factor
        else:
            hi = factor
    return np.ascontiguousarray(best, dtype=np.float32), float(scale), [int(a) for a in anchor]


def mixed_terrains(assignments, size, seed, extent, limits, legacy_generator):
    plan = _strata(assignments, seed, limits)
    result = []
    for i in sorted(plan):
        recipe, family, layout, area_bin, target = plan[i]
        shape_seed = int(np.random.SeedSequence([seed, i, 1701]).generate_state(1)[0])
        if recipe == "legacy":
            field = legacy_generator(size, seed=shape_seed, extent_m=extent, family=family)
            base = {"recipe": recipe, "seed": shape_seed, "family": family}
        else:
            base = island_descriptor(seed=shape_seed, family=family, layout=layout)
            field = height_from_descriptor(base, size, extent_m=extent)
        height, scale, anchor = _scale_footprint(field, target)
        desc = {"recipe": MIXED_RECIPE, "base": base, "base_grid_size": size,
                "xy_warp": "fixed_edges_rational_v1", "factor": scale, "anchor_rc": anchor,
                "requested_land_fraction": target}
        terrain_id = f"procedural_{MIXED_RECIPE}_{seed}_{i:06d}"
        source = {"kind": "procedural", "family": family, "layout": layout if recipe != "legacy" else "radial",
                  "geometry_recipe": MIXED_RECIPE, "base_geometry_recipe": recipe, "seed": shape_seed,
                  "land_fraction_bin": area_bin, "requested_land_fraction": target,
                  "land_fraction": float((height >= 0).mean()), "geometry_descriptor": desc,
                  "geometry_descriptor_sha256": descriptor_sha256(desc), "license": "project-generated",
                  "vertical_reference": "known_water_level_zero"}
        result.append({"terrain_id": terrain_id, "group_id": terrain_id, "split": assignments[i],
                       "height_m": height, "valid_mask": np.ones_like(height, dtype=bool),
                       "water_level_m": 0., "source": source})
    return result


def paired_camera(height, extent_m, image_size, rng, *, pair, is_far, high_angle):
    """Use identical random draws for both views in each near/far pair."""
    elevation = float(rng.uniform(57., 82.) if high_angle else rng.uniform(28., 53.))
    fov = float(rng.uniform(50., 58.))
    near, far = float(rng.uniform(1.22, 1.38)), float(rng.uniform(1.70, 1.90))
    factor = far if is_far else near
    camera = make_camera(extent_m, image_size, elevation_deg=elevation, distance_factor=factor,
                         fov_deg=fov, target_height_m=.05*extent_m)
    land = grid_world(height, extent_m)[height >= 0]
    if not len(land):
        raise ValueError("Paired camera requires terrain with land")
    uv, z = project_points(land, camera)
    in_frame = (z > camera["near_m"]) & (uv >= 0).all(axis=1) & (uv <= image_size-1).all(axis=1)
    camera.update(camera_recipe=PAIRED_CAMERA, camera_pair_id=pair, distance_role="far" if is_far else "near",
                  distance_factor=factor, view_band="high" if high_angle else "low",
                  land_nodes_in_frame_fraction=float(in_frame.mean()))
    return camera
