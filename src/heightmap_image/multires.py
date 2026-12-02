"""Controlled target-resolution variants from one native rendered corpus.

RGB, optical depths, camera and split/group identities remain unchanged. Height
targets use bilinear node-centred metre sampling. Target visibility is raycast
against the original native terrain, not a low-resolution surface accidentally
paired with a different image. Training normalization is fitted anew.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import map_coordinates

from .data import (_geometry_digest, _safe_path, audit_dataset, dataset_fingerprint,
                   load_records, sha256_file)
from .geometry import grid_world, project_points, validate_camera
from .rendering import _intersect
from .synthetic import _digest, _write_json, _write_npz

RESAMPLING_PROTOCOL = "node-centred-targets-v1"


def resample_height_grid(height_m, valid_mask, size):
    """Bilinear samples on the same closed physical extent, with valid support."""
    height = np.asarray(height_m, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if height.ndim != 2 or height.shape[0] != height.shape[1] or valid.shape != height.shape:
        raise ValueError("Expected square height and valid grids of the same shape")
    if isinstance(size, bool) or not isinstance(size, int) or not 3 <= size <= height.shape[0]:
        raise ValueError("Target size must be >=3 and no larger than the native grid")
    if not valid.any() or not np.isfinite(height[valid]).all():
        raise ValueError("Valid source heights must be finite")
    coordinates = np.linspace(0., height.shape[0]-1., size)
    row, col = np.meshgrid(coordinates, coordinates, indexing="ij")
    weights = map_coordinates(valid.astype(np.float64), [row, col], order=1,
                               mode="nearest", prefilter=False)
    total = map_coordinates(np.where(valid, height, 0.), [row, col], order=1,
                             mode="nearest", prefilter=False)
    support = weights >= 1.-1e-7
    values = np.where(support, total/np.maximum(weights, 1e-12), 0.)
    return values.astype(np.float32), support


def _native_visibility(native_height, target_height, valid, water, extent, camera):
    _, transform = validate_camera(camera)
    origin = transform[:3, 3]
    nodes = grid_world(target_height, extent)
    uv, depth = project_points(nodes, camera)
    near, far = float(camera.get("near_m", .01)), float(camera.get("far_m", extent*8))
    in_frame = ((uv[..., 0] >= 0) & (uv[..., 0] <= camera["width"]-1) &
                (uv[..., 1] >= 0) & (uv[..., 1] <= camera["height"]-1) &
                (depth > near) & (depth < far))
    rays = (nodes-origin)/np.where(depth != 0., depth, 1.)[..., None]
    candidates = valid & ~water & in_frame
    first = np.full(target_height.shape, np.nan, dtype=np.float32)
    first[candidates] = _intersect(native_height, extent, origin, rays[candidates], near, far)
    tolerance = max(1e-3, extent/(native_height.shape[0]-1)*.02)
    return valid & ~water & in_frame & np.isfinite(first) & (np.abs(first-depth) <= tolerance)


def _copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def derive_resolution_dataset(source_dir, output_dir, *, height_size, progress_callback=None):
    """Create/reuse an audited resolution variant; never upsample low targets.

    Derive every resolution directly from the native source. An interrupted
    build resumes verified progress entries; changed input or committed output
    files fail instead of being silently overwritten. Callback events are
    emitted once per finished terrain and on complete cache reuse.
    """
    source, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Source and output datasets must be separate non-nested directories")
    if isinstance(height_size, bool) or not isinstance(height_size, int) or height_size < 8:
        raise ValueError("height_size must be an integer >=8")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None")
    source_audit = audit_dataset(source)
    if height_size > source_audit["height_size"]:
        raise ValueError("A detail experiment must not upsample a smaller native heightmap")
    source_metadata = json.loads((source/"dataset.json").read_text(encoding="utf-8"))
    if source_metadata.get("generation_config", {}).get("generator") == RESAMPLING_PROTOCOL:
        raise ValueError("Derive every resolution directly from the native rendered source")
    source_fingerprint = dataset_fingerprint(source)
    rows = load_records(source)
    request = {"generator": RESAMPLING_PROTOCOL, "source_dataset_fingerprint": source_fingerprint,
               "source_generation_sha256": source_metadata.get("config_sha256"),
               "source_height_size": source_audit["height_size"], "height_size": height_size,
               "height_resampling": "bilinear_align_endpoints_valid_support",
               "visibility": "target_nodes_raytested_against_native_geometry",
               "rgb_policy": "byte_identical_to_native_source"}
    config_sha = _digest(request)
    output.mkdir(parents=True, exist_ok=True)
    receipt = output/"dataset.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != config_sha or previous.get("generation_config") != request:
            raise ValueError("Output directory contains another resolution recipe")
        if previous.get("status") == "complete":
            result = {**audit_dataset(output), "reused": True}
            if progress_callback:
                progress_callback({"phase": "derive", "reused": True,
                    "completed_terrains": result["terrains"], "total_terrains": result["terrains"],
                    "completed_samples": result["samples"], "total_samples": result["samples"]})
            return result
    elif any(output.iterdir()):
        raise ValueError("Output directory is not empty and has no resolution receipt")
    metadata = {"schema_version": 1, "status": "building", "generation_config": request,
                "config_sha256": config_sha,
                "coordinate_convention": source_metadata.get("coordinate_convention"),
                "height_orientation": "row0_north_camera_bottom", "grid": "node_centred",
                "renderer": source_metadata.get("renderer", "native_source")}
    _write_json(receipt, metadata)
    progress_path = output/"progress.jsonl"
    done = {}
    if progress_path.exists():
        lines = progress_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines)-1:
                    raise ValueError("Invalid resolution progress manifest")
                break
            if row["sample_id"] in done:
                raise ValueError("Repeated resolution progress sample")
            for path_key, hash_key in (("rgb_path", "rgb_sha256"), ("height_path", "height_sha256"),
                                       ("aux_path", "aux_sha256")):
                if sha256_file(_safe_path(output, row[path_key])) != row[hash_key]:
                    raise ValueError("A completed resolution sample was modified")
            done[row["sample_id"]] = row
        if not set(done).issubset({r["sample_id"] for r in rows}):
            raise ValueError("Resolution progress contains unknown source samples")
        progress_path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n"
                                        for r in done.values()), encoding="utf-8")
    records, seen_terrains, training_terrains, training_groups = [], set(), set(), set()
    count, mean, m2, minimum, maximum = 0, 0., 0., np.inf, -np.inf
    last_height_path, last_terrain = None, None
    native_height = target_height = target_valid = None
    view_visibility = {}
    master_digests = {}
    target_hashes = {}
    total_terrains = len({r["terrain_id"] for r in rows})
    for index, original in enumerate(rows):
        terrain_id = original["terrain_id"]
        if terrain_id != last_terrain:
            view_visibility.clear()
            last_terrain = terrain_id
        if original["height_path"] != last_height_path:
            with np.load(_safe_path(source, original["height_path"]), allow_pickle=False) as data:
                native_height = np.asarray(data["height_m"], dtype=np.float32)
                native_valid = np.asarray(data["valid_mask"], dtype=bool)
            if not native_valid.all() or not np.isfinite(native_height).all():
                raise ValueError("Native ray visibility requires a fully valid rendered source terrain")
            target_height, target_valid = resample_height_grid(native_height, native_valid, height_size)
            last_height_path = original["height_path"]
            if last_height_path not in master_digests:
                master_digests[last_height_path] = _geometry_digest(native_height, native_valid, original["extent_m"])
        if terrain_id not in seen_terrains:
            seen_terrains.add(terrain_id)
            if original["split"] == "train":
                training_terrains.add(terrain_id)
                training_groups.add(original["group_id"])
                values = target_height[target_valid].astype(np.float64)
                batch_count, batch_mean = values.size, float(values.mean())
                total = count+batch_count
                delta = batch_mean-mean
                m2 += float(np.square(values-batch_mean).sum())+delta**2*count*batch_count/total
                mean += delta*batch_count/total
                count = total
                minimum, maximum = min(minimum, float(values.min())), max(maximum, float(values.max()))
        if original["sample_id"] in done:
            row = done[original["sample_id"]]
            if row["rgb_sha256"] != original["rgb_sha256"] or row["camera"] != original["camera"]:
                raise ValueError("Resolution progress no longer matches source RGB/camera")
            records.append(row)
        else:
            row = copy.deepcopy(original)
            water_level = original.get("water_level_m")
            if water_level is not None and not np.isfinite(water_level):
                raise ValueError("Source water_level_m must be finite or None")
            with np.load(_safe_path(source, original["aux_path"]), allow_pickle=False) as data:
                aux = {key: np.asarray(data[key]).copy() for key in data.files}
            if water_level is None:
                position = np.linspace(0., native_height.shape[0]-1., height_size)
                rr, cc = np.meshgrid(position, position, indexing="ij")
                target_water = map_coordinates(aux["water_mask"].astype(np.uint8), [rr, cc],
                    order=0, mode="nearest", prefilter=False).astype(bool)
            else:
                target_water = target_height < water_level
            target_water &= target_valid
            if original["height_path"] not in target_hashes:
                _write_npz(_safe_path(output, row["height_path"]), height_m=target_height,
                           valid_mask=target_valid, water_mask=target_water)
                target_hashes[original["height_path"]] = sha256_file(output/row["height_path"])
            view_key = (original["view_id"], original["height_path"], _digest(original["camera"]))
            if view_key not in view_visibility:
                view_visibility[view_key] = (aux["visible_mask"].copy() if height_size == native_height.shape[0]
                    else _native_visibility(native_height, target_height, target_valid, target_water,
                                             original["extent_m"], original["camera"]))
            aux["visible_mask"] = view_visibility[view_key] & target_valid & ~target_water
            aux["water_mask"] = target_water
            _copy_file(_safe_path(source, original["rgb_path"]), _safe_path(output, row["rgb_path"]))
            _write_npz(_safe_path(output, row["aux_path"]), **aux)
            row.update(height_size=height_size, spacing_m=float(row["extent_m"])/(height_size-1),
                       height_sha256=target_hashes[original["height_path"]],
                       aux_sha256=sha256_file(output/row["aux_path"]))
            row["source"] = {**row.get("source", {}),
                "master_geometry_sha256": master_digests[original["height_path"]]}
            row["target_derivation"] = {"protocol": RESAMPLING_PROTOCOL,
                "source_dataset_fingerprint": source_fingerprint,
                "source_height_sha256": original["height_sha256"],
                "source_height_size": original["height_size"], "height_size": height_size}
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            records.append(row)
        if progress_callback and (index == len(rows)-1 or rows[index+1]["terrain_id"] != terrain_id):
            progress_callback({"phase": "derive", "reused": False, "terrain_id": terrain_id,
                "completed_terrains": len(seen_terrains), "total_terrains": total_terrains,
                "completed_samples": len(records), "total_samples": len(rows)})
    if count == 0:
        raise ValueError("No unique training terrain pixels for normalization")
    normalization = {"schema_version": 1, "method": "train_global_zscore", "split": "train",
        "mean_m": float(mean), "std_m": max(float(np.sqrt(m2/count)), 1e-6),
        "pixel_count": count, "min_m": minimum, "max_m": maximum,
        "terrain_ids": sorted(training_terrains), "source_ids": sorted(training_groups),
        "geometry_weighting": "one_unrotated_target_per_terrain"}
    temporary = output/"manifest.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in records), encoding="utf-8")
    os.replace(temporary, output/"manifest.jsonl")
    _write_json(output/"normalization.json", normalization)
    counts = {"samples": len(records), "terrains": len(seen_terrains),
              "groups": len({r["group_id"] for r in records}),
              "splits": dict(Counter(r["split"] for r in records)),
              "terrain_splits": dict(Counter(next(r["split"] for r in records if r["terrain_id"] == t)
                                              for t in sorted(seen_terrains)))}
    _write_json(receipt, {**metadata, "status": "complete", "counts": counts,
                         "manifest_sha256": sha256_file(output/"manifest.jsonl"),
                         "normalization_sha256": sha256_file(output/"normalization.json")})
    return {**audit_dataset(output), "reused": False}
