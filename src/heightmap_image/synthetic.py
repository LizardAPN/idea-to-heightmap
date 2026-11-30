"""Procedural + prepared-DEM pair generation with resumable, audited receipts.

The default corpus is deliberately a small executable synthetic benchmark.
Real DEMs retain their geographic splits; each imported patch is uniformly
scaled to the requested physical extent, recentered vertically, and rendered
with its transformation recorded. A DEM height threshold is never called a
water label. Procedural oceans and lake basins share a known zero-metre water
plane in this first generator.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .data import audit_dataset, sha256_file
from .geometry import CONVENTION, make_camera
from .rendering import STYLES, render_heightfield

GENERATOR_VERSION = "perspective-pairs-v1"
FAMILIES = ("island", "lake_cliffs", "ridges", "canyon", "plateau")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temp, path)


def _write_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, path)


def _smooth_noise(rng, size, scale):
    noise = gaussian_filter(rng.normal(size=(size, size)), sigma=max(.7, size/scale), mode="reflect")
    noise -= noise.mean()
    return noise/(noise.std()+1e-9)


def _sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -50, 50)))


def procedural_heightmap(size=64, *, seed=42, extent_m=1024., family="island") -> np.ndarray:
    """Return a finite metre-valued island heightfield, with known sea level 0."""
    if not isinstance(size, int) or size < 8 or family not in FAMILIES:
        raise ValueError(f"size>=8 and family in {FAMILIES} are required")
    if not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("extent_m must be positive")
    rng = np.random.default_rng(seed)
    x, z = np.meshgrid(np.linspace(-1, 1, size), np.linspace(1, -1, size))
    coarse = _smooth_noise(rng, size, 7)
    medium = _smooth_noise(rng, size, 20)
    fine = _smooth_noise(rng, size, 50)
    theta = np.arctan2(z, x)
    aspect = rng.uniform(.85, 1.12)
    radial = np.sqrt((x/aspect)**2+(z*aspect)**2)
    coast_radius = rng.uniform(.73, .86)+.055*np.sin(3*theta+rng.uniform(-math.pi, math.pi))+.04*coarse
    coast = _sigmoid((coast_radius-radial)/.065)
    relief = extent_m*rng.uniform(.11, .23)
    base = .18+.10*coarse+.025*medium+.009*fine
    if family == "island":
        for _ in range(int(rng.integers(2, 5))):
            cx, cz = rng.uniform(-.4, .4, 2)
            radius = rng.uniform(.16, .36)
            base += rng.uniform(.2, .55)*np.exp(-((x-cx)**2+(z-cz)**2)/(2*radius**2))
    elif family == "ridges":
        angle = rng.uniform(-1, 1)
        across = x*np.cos(angle)+z*np.sin(angle)
        along = -x*np.sin(angle)+z*np.cos(angle)
        ridge = np.exp(-((across-.1*np.sin(along*6))/.16)**2)
        base += ridge*(.62+.10*np.cos(along*13))+.16*np.abs(medium)
    elif family == "plateau":
        plateau = _sigmoid((.52-radial+.055*coarse)/.027)
        base = .16+.63*plateau+.012*medium+.004*fine
    elif family == "canyon":
        plateau = _sigmoid((.75-radial)/.065)
        channel = x-.13*np.sin(5*z+rng.uniform(-1, 1))
        valley = np.exp(-np.abs(channel/.12)**3)
        branch = np.exp(-((x+.5*z+.16)/.10)**2)*_sigmoid((z-.05)/.08)
        base = .18+.60*plateau-.51*valley-.16*branch+.02*medium
    else:  # lake_cliffs: open southern approach and elevated northern walls.
        cx, cz = rng.uniform(-.12, .12), rng.uniform(-.02, .13)
        lake_radius = rng.uniform(.20, .30)
        lake_r = np.sqrt(((x-cx)/1.2)**2+(z-cz)**2)
        ring = _sigmoid((lake_r-lake_radius)/.024)*_sigmoid((lake_radius+.24-lake_r)/.035)
        wall_side = _sigmoid((z-cz+.03)/.035)
        base = .20+.58*ring*wall_side+.025*medium
        basin = _sigmoid((lake_radius-lake_r)/.020)
        # Deep, connected bowl below the known zero water plane.
        base = base*(1-basin)-.08*basin
    seabed = -extent_m*rng.uniform(.025, .055)
    height = seabed*(1-coast)+relief*np.maximum(base, -.15)*coast
    # A gentle erosion-like smoothing step preserves plateaus and cliff edges;
    # it is not advertised as a physical hydraulic simulation.
    height = .85*height+.15*gaussian_filter(height, sigma=.65)
    return height.astype(np.float32)


def _procedural_terrains(count, size, seed, extent):
    if count == 0:
        return []
    if count < 3:
        raise ValueError("At least three procedural terrains are needed for independent train/val/test")
    order = np.random.default_rng(seed).permutation(count)
    holdout = max(1, int(round(count*.15)))
    holdout = min(holdout, (count-1)//2)
    assignments = {int(i): "train" for i in order}
    assignments.update({int(i): "val" for i in order[:holdout]})
    assignments.update({int(i): "test" for i in order[holdout:2*holdout]})
    result = []
    for index in range(count):
        terrain_seed = int(np.random.SeedSequence([seed, index, 1701]).generate_state(1)[0])
        family = FAMILIES[index % len(FAMILIES)]
        height = procedural_heightmap(size, seed=terrain_seed, extent_m=extent, family=family)
        terrain_id = f"procedural_{seed}_{index:06d}"
        result.append({"terrain_id": terrain_id, "group_id": terrain_id, "split": assignments[index],
                       "height_m": height, "valid_mask": np.ones_like(height, dtype=bool),
                       "water_level_m": 0., "source": {"kind": "procedural", "family": family,
                       "seed": terrain_seed, "license": "project-generated", "vertical_reference": "known_water_level_zero"}})
    return result


def _import_dem_terrains(processed_dir, size, extent, maximum):
    from heightmap_data.analysis import audit_splits, load_manifest, load_patch
    root = Path(processed_dir).resolve()
    rows = load_manifest(root)
    summary_path = root/"summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    audit = audit_splits(rows, summary)
    if not audit["source_separation_passed"] or not audit["geographic_separation_verified"]:
        raise ValueError("Prepared DEM requires verified geographic train/val/test separation")
    region_splits = {}
    for row in rows:
        region = row["region"]
        if region in region_splits and region_splits[region] != row["split"]:
            raise ValueError("One DEM region is used in multiple splits")
        region_splits[region] = row["split"]
    # Round-robin split selection prevents a small limit from selecting train only.
    pools = {split: iter(sorted((r for r in rows if r["split"] == split), key=lambda r: r["patch_id"]))
             for split in ("train", "val", "test")}
    selected = []
    while len(selected) < (maximum if maximum is not None else len(rows)):
        added = False
        for split, pool in pools.items():
            row = next(pool, None)
            if row is not None:
                selected.append(row)
                added = True
                if maximum is not None and len(selected) >= maximum:
                    break
        if not added:
            break
    output = []
    for row in selected:
        patch = load_patch(root, row)
        height, valid = patch["height_m"][0], patch["valid_mask"][0]
        if not valid.all():
            raise ValueError("Rendering requires fully valid DEM patches; prepare min_valid_fraction=1")
        source_extent = (height.shape[0]-1)*float(row["resolution_m"])
        if height.shape[0] != height.shape[1] or source_extent <= 0:
            raise ValueError("DEM patches must be square metric grids")
        vertical_reference = float(np.median(height))
        scale = extent/source_extent
        positions = np.linspace(0, height.shape[0]-1, size)
        rr, cc = np.meshgrid(positions, positions, indexing="ij")
        height = (map_coordinates(height.astype(np.float64), [rr, cc], order=1, mode="nearest")-vertical_reference)*scale
        source = {"kind": "prepared_dem", "patch_id": row["patch_id"], "source_id": row["source_id"],
                  "region": row["region"], "source_sha256": row.get("source_sha256"),
                  "patch_sha256": row["sha256"], "source_bounds_wgs84": row.get("source_bounds_wgs84"),
                  "source_extent_m": source_extent, "uniform_scale": scale,
                  "source_reference_height_m": vertical_reference,
                  "vertical_reference": "source_patch_median_then_uniform_metric_scale",
                  "source_vertical_datum": row.get("vertical_datum", summary.get("vertical_datum")),
                  "license": summary.get("license", "see prepared dataset provenance")}
        key = hashlib.sha256((str(row["source_id"])+":"+row["patch_id"]).encode()).hexdigest()[:20]
        group = hashlib.sha256(str(row["region"]).encode()).hexdigest()[:20]
        output.append({"terrain_id": "dem_"+key, "group_id": "dem_region_"+group, "split": row["split"],
                       "height_m": height.astype(np.float32), "valid_mask": np.ones((size, size), dtype=bool),
                       "water_level_m": None, "source": source})
    return output


def _fit_normalization(terrains):
    values = [terrain["height_m"][terrain["valid_mask"]].astype(np.float64)
              for terrain in terrains if terrain["split"] == "train"]
    if not values:
        raise ValueError("No training geometry")
    count = sum(v.size for v in values)
    mean = sum(v.sum() for v in values)/count
    std = max(float(np.sqrt(sum(np.square(v-mean).sum() for v in values)/count)), 1e-6)
    return {"schema_version": 1, "method": "train_global_zscore", "split": "train",
            "mean_m": float(mean), "std_m": std, "pixel_count": count,
            "min_m": float(min(v.min() for v in values)), "max_m": float(max(v.max() for v in values)),
            "terrain_ids": sorted(t["terrain_id"] for t in terrains if t["split"] == "train"),
            "source_ids": sorted({t["group_id"] for t in terrains if t["split"] == "train"}),
            "geometry_weighting": "one_unrotated_target_per_terrain"}


def generate_dataset(output_dir, *, terrain_count=12, height_size=64, image_size=96,
                     views=4, styles=("natural", "toon", "clay"), seed=42, extent_m=1024.,
                     processed_dir=None, max_dem_terrains=None) -> dict:
    """Create independent geometry splits, then render their cameras/styles.

    Existing completed data is verified and reused only for the same recipe.
    Interrupted builds resume completed samples from ``progress.jsonl``. A
    changed recipe or corrupt committed file requires a new output directory;
    this function never silently overwrites an existing dataset.

    ``terrain_count`` counts procedural terrains. Prepared DEM patches are
    additionally imported when ``processed_dir`` is supplied; set count=0 for
    a DEM-only corpus. Camera yaw is absorbed into target rot90, so all output
    targets use camera-bottom coordinates. View counts >4 vary elevation/FOV.
    """
    for name, value, minimum in (("terrain_count", terrain_count, 0), ("height_size", height_size, 8),
                                  ("image_size", image_size, 16), ("views", views, 1)):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("extent_m must be positive")
    styles = tuple(styles)
    if not styles or len(set(styles)) != len(styles) or any(style not in STYLES for style in styles):
        raise ValueError(f"styles must be a nonempty unique subset of {STYLES}")
    if max_dem_terrains is not None and (not isinstance(max_dem_terrains, int) or max_dem_terrains < 1):
        raise ValueError("max_dem_terrains must be None or a positive integer")
    processed_fingerprint = None
    if processed_dir is not None:
        processed_root = Path(processed_dir)
        processed_fingerprint = sha256_file(processed_root/"manifest.jsonl")
        if (processed_root/"normalization.json").exists():
            processed_fingerprint += sha256_file(processed_root/"normalization.json")
        processed_fingerprint = hashlib.sha256(processed_fingerprint.encode()).hexdigest()
    config = {"generator": GENERATOR_VERSION, "terrain_count": terrain_count, "height_size": height_size,
              "image_size": image_size, "views": views, "styles": list(styles), "seed": seed,
              "extent_m": float(extent_m), "processed_fingerprint": processed_fingerprint,
              "max_dem_terrains": max_dem_terrains}
    config_sha = _digest(config)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root/"dataset.json"
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != config_sha:
            raise ValueError("Output directory contains another generation recipe; choose a new output_dir")
        if previous.get("status") == "complete":
            return {**audit_dataset(root), "reused": True}
    elif any(root.iterdir()):
        raise ValueError("Output directory is not empty and has no generation receipt")
    metadata = {"schema_version": 1, "status": "building", "generation_config": config,
                "config_sha256": config_sha, "coordinate_convention": CONVENTION,
                "height_orientation": "row0_north_camera_bottom", "grid": "node_centred",
                "renderer": "cpu-heightfield-v1"}
    _write_json(receipt_path, metadata)
    terrains = _procedural_terrains(terrain_count, height_size, seed, extent_m)
    if processed_dir is not None:
        terrains += _import_dem_terrains(processed_dir, height_size, extent_m, max_dem_terrains)
    if {t["split"] for t in terrains} != {"train", "val", "test"}:
        raise ValueError("Need independent train, val and test geometry")
    normalization = _fit_normalization(terrains)
    progress_path = root/"progress.jsonl"
    done = {}
    if progress_path.exists():
        lines = progress_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines)-1:
                    raise ValueError("Invalid progress manifest")
                break  # A process terminated in the middle of its final append.
            for path_key, hash_key in (("rgb_path", "rgb_sha256"), ("height_path", "height_sha256"), ("aux_path", "aux_sha256")):
                path = (root/row[path_key]).resolve()
                if not path.is_relative_to(root) or sha256_file(path) != row[hash_key]:
                    raise ValueError("A completed sample was modified; use a new output directory")
            if row["sample_id"] in done:
                raise ValueError("Repeated completed sample")
            done[row["sample_id"]] = row
        # Replace a possible partial final append with the verified prefix.
        progress_path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in done.values()), encoding="utf-8")
    records = []
    for terrain in terrains:
        terrain_id = terrain["terrain_id"]
        for view in range(views):
            rotation = view % 4
            height = np.ascontiguousarray(np.rot90(terrain["height_m"], rotation))
            valid = np.ascontiguousarray(np.rot90(terrain["valid_mask"], rotation))
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{terrain_id}:{view}".encode()).digest()[:8], "little"))
            camera = make_camera(extent_m, image_size, elevation_deg=float(rng.uniform(25, 52)),
                                 distance_factor=float(rng.uniform(1.45, 1.9)), fov_deg=float(rng.uniform(42, 56)),
                                 target_height_m=float(np.median(height)+.15*(np.max(height)-np.min(height))))
            camera["source_yaw_quadrants"] = rotation
            target_path = f"terrains/{terrain_id}_r{rotation}.npz"
            map_water = height < terrain["water_level_m"] if terrain["water_level_m"] is not None else np.zeros_like(valid)
            file = root/target_path
            if file.exists():
                with np.load(file, allow_pickle=False) as existing:
                    if not np.array_equal(existing["height_m"], height) or not np.array_equal(existing["valid_mask"], valid):
                        raise ValueError("Existing target geometry differs from deterministic generation")
            else:
                _write_npz(file, height_m=height, valid_mask=valid, water_mask=map_water)
            target_sha = sha256_file(file)
            for style in styles:
                sample_id = f"{terrain_id}_v{view:03d}_{style}"
                if sample_id in done:
                    records.append(done[sample_id])
                    continue
                render_seed = int.from_bytes(hashlib.sha256(f"{seed}:{terrain_id}:{view}:{style}".encode()).digest()[:8], "little")
                rendered = render_heightfield(height, extent_m, camera, style=style, seed=render_seed,
                                               water_level_m=terrain["water_level_m"])
                rgb_path, aux_path = f"images/{sample_id}.png", f"aux/{sample_id}.npz"
                (root/"images").mkdir(exist_ok=True)
                image_temp = root/(rgb_path+".tmp")
                Image.fromarray(rendered["rgb"]).save(image_temp, format="PNG")
                os.replace(image_temp, root/rgb_path)
                _write_npz(root/aux_path, **{key: value for key, value in rendered.items() if key != "rgb"})
                record = {"schema_version": 1, "sample_id": sample_id, "terrain_id": terrain_id,
                          "group_id": terrain["group_id"], "split": terrain["split"], "style_id": style,
                          "view_id": view, "rgb_path": rgb_path, "height_path": target_path, "aux_path": aux_path,
                          "rgb_sha256": sha256_file(root/rgb_path), "height_sha256": target_sha,
                          "aux_sha256": sha256_file(root/aux_path), "extent_m": float(extent_m),
                          "spacing_m": float(extent_m)/(height_size-1), "height_size": height_size,
                          "camera": camera, "source": terrain["source"], "renderer": "cpu-heightfield-v1",
                          "water_level_m": terrain["water_level_m"], "target_rotation_quadrants": rotation}
                with progress_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False)+"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                records.append(record)
    expected = len(terrains)*views*len(styles)
    if len(records) != expected:
        raise RuntimeError("Incomplete generated corpus")
    manifest_tmp = root/"manifest.jsonl.tmp"
    manifest_tmp.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False)+"\n" for row in records), encoding="utf-8")
    os.replace(manifest_tmp, root/"manifest.jsonl")
    _write_json(root/"normalization.json", normalization)
    counts = {"samples": len(records), "terrains": len(terrains), "groups": len({t["group_id"] for t in terrains}),
              "splits": dict(Counter(row["split"] for row in records)),
              "terrain_splits": dict(Counter(t["split"] for t in terrains))}
    _write_json(receipt_path, {**metadata, "status": "complete", "counts": counts,
                             "manifest_sha256": sha256_file(root/"manifest.jsonl"),
                             "normalization_sha256": sha256_file(root/"normalization.json")})
    return {**audit_dataset(root), "reused": False}
