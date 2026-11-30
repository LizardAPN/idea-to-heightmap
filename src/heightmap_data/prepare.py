"""Deterministic geographic splits, metric DEM patches and train-only statistics."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from .geo import (read_raster, reproject_dem, slope_degrees, iter_patch_windows,
                  patch_geotransform, raster_bounds)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Dataset paths must stay within the project root.")
    return path


def prepare_dataset(config: dict, root: Path, force: bool = False) -> dict:
    """Prepare one versioned dataset without changing source rasters.

    Existing output is never silently overwritten. With ``force=True`` it is
    renamed to a timestamped sibling backup only after the new run succeeds.
    Patches have metres in ``height_m`` and explicit validity; normalization is
    saved separately and fitted using training pixels only.
    """
    root = Path(root).resolve()
    raw = _resolve(root, config["paths"]["raw"])
    output = _resolve(root, config["paths"]["processed"])
    if output == root or raw == output or raw.is_relative_to(output):
        raise ValueError("Processed path must be a separate dataset directory.")
    sources = config["sources"]
    if not sources:
        raise ValueError("No sources configured.")
    resolution = float(config["resolution_m"])
    size, stride = int(config["patch_size"]), int(config.get("stride", config["patch_size"]))
    if not math.isfinite(resolution) or resolution <= 0 or size < 3 or stride < 1:
        raise ValueError("Positive metric resolution, patch_size >= 3 and stride >= 1 are required.")
    if stride < size:
        raise ValueError("This pilot requires non-overlapping windows: stride >= patch_size.")
    valid_min = float(config.get("min_valid_fraction", 1.0))
    land_min, land_max = float(config.get("min_land_fraction", 0)), float(config.get("max_land_fraction", 1))
    min_relief, land_threshold = float(config.get("min_relief_m", 0)), float(config.get("land_threshold_m", 1))
    if not all(math.isfinite(v) for v in (valid_min, land_min, land_max, min_relief, land_threshold)):
        raise ValueError("Patch filtering thresholds must be finite.")
    if not (0 <= valid_min <= 1 and 0 <= land_min <= land_max <= 1 and min_relief >= 0):
        raise ValueError("Invalid patch filtering thresholds.")
    source_info, seen_ids, region_splits = [], set(), {}
    for source in sources:
        sid, region, split = source["id"], source["region"], source["split"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in seen_ids:
            raise ValueError(f"Invalid or duplicated source id: {sid}")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown geographic split: {split}")
        if region in region_splits and region_splits[region] != split:
            raise ValueError(f"Region {region} occurs in multiple splits.")
        region_splits[region] = split
        seen_ids.add(sid)
        source_path = (raw / source["filename"]).resolve()
        if not source_path.is_relative_to(raw):
            raise ValueError("Source filename must remain inside raw data directory.")
        checksum = _sha256(source_path)
        expected = source.get("sha256")
        if expected and checksum.lower() != expected.lower():
            raise ValueError(f"Checksum mismatch: {sid}")
        _, _, meta = read_raster(source_path)
        if meta["epsg"] != 4326:
            raise ValueError(f"Unexpected source CRS in {sid}: {meta['crs']}")
        entry = dict(source, source_sha256=checksum, source_bounds_wgs84=meta["bounds"], source_path=source_path)
        for prior in source_info:
            if prior["split"] == split:
                continue
            if prior["source_sha256"] == checksum:
                raise ValueError("Identical source bytes cannot occur across splits.")
            a, b = prior.get("bbox_wgs84", prior["source_bounds_wgs84"]), source.get("bbox_wgs84", meta["bounds"])
            if min(a[2], b[2]) - max(a[0], b[0]) > 1e-8 and min(a[3], b[3]) - max(a[1], b[1]) > 1e-8:
                raise ValueError(f"Geographic overlap across splits: {prior['id']} and {sid}")
        source_info.append(entry)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if output.exists() and not force:
        state_path = output / "prepare_metadata.json"
        if not state_path.exists():
            raise FileExistsError(f"{output} has no completed preparation metadata; choose another path or use --force.")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        current_hashes = {s["id"]: s["source_sha256"] for s in source_info}
        if not state.get("completed") or state.get("config_sha256") != config_hash or state.get("source_hashes") != current_hashes:
            raise FileExistsError(f"{output} belongs to different inputs/configuration; choose another path or use --force.")
        for relative, expected_hash in state.get("output_hashes", {}).items():
            artifact = _resolve(output, relative)
            if not artifact.is_file() or _sha256(artifact) != expected_hash:
                raise ValueError(f"Prepared metadata or raster missing or changed: {artifact}. Use --force to rebuild.")
        for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            patch = _resolve(output, record["path"])
            if not patch.is_file() or _sha256(patch) != record["sha256"]:
                raise ValueError(f"Prepared patch missing or changed: {patch}. Use --force to create a fresh dataset.")
        return dict(json.loads((output / "summary.json").read_text(encoding="utf-8")), reused=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    (staging / "patches").mkdir()
    (staging / "projected").mkdir()
    rows, per_source, train_sources, geometry_hashes = [], [], set(), {}
    train_count, train_mean, train_m2 = 0, 0.0, 0.0
    split_counts, rejection_counts = Counter(), Counter()
    try:
        for source in source_info:
            sid, split = source["id"], source["split"]
            projected_path = staging / "projected" / f"{sid}.tif"
            geo = reproject_dem(source["source_path"], projected_path, source["crs"], resolution,
                                source.get("bbox_wgs84"), config.get("source_crs", "EPSG:4326"))
            height, valid, _ = read_raster(projected_path)
            slope = slope_degrees(height, valid, resolution)
            counts, candidates = Counter(), 0
            for row, col in iter_patch_windows(height.shape, size, stride):
                candidates += 1
                h = height[row:row + size, col:col + size].copy()
                v = valid[row:row + size, col:col + size].copy()
                s = slope[row:row + size, col:col + size].copy()
                valid_fraction = float(v.mean())
                if not v.any() or valid_fraction + 1e-12 < valid_min:
                    counts["insufficient_valid"] += 1
                    continue
                land = v & (h > land_threshold)
                land_fraction = float(land.sum() / v.sum())
                if land_fraction < land_min or land_fraction > land_max:
                    counts["land_fraction"] += 1
                    continue
                pixels = h[v].astype(np.float64)
                relief = float(np.ptp(pixels))
                if relief < min_relief:
                    counts["low_relief"] += 1
                    continue
                patch_id = f"{sid}_r{row:06d}_c{col:06d}"
                path = f"patches/{patch_id}.npz"
                gt = patch_geotransform(geo["geotransform"], row, col)
                geometry_hash = hashlib.sha256(np.nan_to_num(h, nan=-9999.0).astype("<f4").tobytes()
                                               + v.astype(np.uint8).tobytes()).hexdigest()
                if geometry_hash in geometry_hashes and geometry_hashes[geometry_hash] != split:
                    raise ValueError(f"Exact duplicate patch across splits: {patch_id}")
                geometry_hashes[geometry_hash] = split
                finite_slopes = s[np.isfinite(s)]
                record = {
                    "patch_id": patch_id, "path": path, "source_id": sid,
                    "region": source["region"], "split": split, "row": row, "col": col,
                    "height": size, "width": size, "resolution_m": resolution,
                    "valid_fraction": valid_fraction, "land_fraction": land_fraction,
                    "height_min_m": float(pixels.min()), "height_max_m": float(pixels.max()),
                    "height_mean_m": float(pixels.mean()), "height_std_m": float(pixels.std()),
                    "relief_m": relief,
                    "slope_mean_deg": _finite_or_none(finite_slopes.mean()) if finite_slopes.size else None,
                    "slope_p95_deg": float(np.percentile(finite_slopes, 95)) if finite_slopes.size else None,
                    "source_sha256": source["source_sha256"], "geometry_sha256": geometry_hash,
                    "height_sha256": geometry_hash,
                    "source_bounds_wgs84": source["source_bounds_wgs84"],
                    "crs": geo["crs"], "geotransform": gt, "bounds_m": raster_bounds(gt, size, size),
                    "height_unit": "m", "vertical_datum": config.get("vertical_datum", "source_unchanged"),
                    "land_proxy_definition": f"valid & height_m > {land_threshold:g}; not a water mask",
                    "pixel_convention": "north-up raster cells; heights sampled at pixel centres",
                }
                np.savez_compressed(staging / path, height_m=h[None].astype(np.float32),
                                    valid_mask=v[None], land_proxy=land[None], slope_deg=s[None].astype(np.float32),
                                    metadata=np.asarray(json.dumps(record, ensure_ascii=False, allow_nan=False)))
                record["sha256"] = _sha256(staging / path)
                rows.append(record)
                counts["accepted"] += 1
                split_counts[split] += 1
                if split == "train":
                    n = len(pixels)
                    mean, m2 = float(pixels.mean()), float(np.sum((pixels - pixels.mean()) ** 2))
                    delta, combined = mean - train_mean, train_count + n
                    train_m2 += m2 + delta * delta * train_count * n / combined
                    train_mean += delta * n / combined
                    train_count = combined
                    train_sources.add(sid)
            per_source.append({"id": sid, "region": source["region"], "split": split,
                               "source_sha256": source["source_sha256"], "candidates": candidates,
                               "counts": dict(counts), "projected": geo})
            rejection_counts.update({k: v for k, v in counts.items() if k != "accepted"})
        if train_count == 0:
            raise ValueError("No training pixels survived filtering. Inspect geometry and thresholds.")
        std = math.sqrt(train_m2 / train_count)
        if not math.isfinite(std) or std < 1e-6:
            raise ValueError("Training elevations have zero/invalid variance.")
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as stream:
            for record in rows:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        scalar_fields = [key for key, value in rows[0].items() if not isinstance(value, (list, dict))]
        with (staging / "patches.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=scalar_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        normalization = {"method": "train_global_zscore", "split": "train", "mean_m": train_mean,
                         "std_m": std, "pixel_count": train_count, "source_ids": sorted(train_sources),
                         "count": train_count,
                         "formula": "(height_m - mean_m) / std_m; retain valid_mask",
                         "inverse": "height_m = normalized * std_m + mean_m",
                         "weighting": "valid pixels in accepted non-overlapping training patches",
                         "note": "No per-patch min/max rescaling; real source elevations are preserved."}
        _json(staging / "normalization.json", normalization)
        _json(staging / "config.snapshot.json", config)
        summary = {"schema_version": 1, "dataset_id": config.get("dataset_id", output.name),
                   "created_utc": datetime.now(timezone.utc).isoformat(), "total_patches": len(rows),
                   "split_counts": dict(split_counts), "rejected": dict(rejection_counts),
                   "resolution_m": resolution, "patch_size": size, "stride": stride,
                   "patch_footprint_m": size * resolution, "patch_sample_span_m": (size - 1) * resolution,
                   "sources": per_source, "normalization": normalization,
                   "incomplete_edge_windows": "omitted; not included in candidate counts",
                   "land_proxy_warning": "Elevation threshold is not an authoritative ocean/lake classification.",
                   "scope": "Small geographically held-out pilot; terrain fragments, not complete island examples."}
        _json(staging / "summary.json", summary)
        checked_files = ["manifest.jsonl", "patches.csv", "normalization.json", "summary.json", "config.snapshot.json"]
        checked_files += [f"projected/{source['id']}.tif" for source in source_info]
        _json(staging / "prepare_metadata.json", {"completed": True, "pipeline_version": 1,
                                                  "config_sha256": config_hash,
                                                  "source_hashes": {s["id"]: s["source_sha256"] for s in source_info},
                                                  "output_hashes": {name: _sha256(staging / name) for name in checked_files}})
        if output.exists():
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = output.with_name(output.name + ".backup-" + suffix)
            output.rename(backup)
        staging.rename(output)
        return summary
    except Exception as exc:
        # Keep partial output for diagnosis; never delete potentially valuable data.
        _json(staging / "FAILED.json", {"error": str(exc), "type": type(exc).__name__})
        raise
