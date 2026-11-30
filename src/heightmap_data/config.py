"""Small, explicit configuration contract for the DEM pilot."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from urllib.parse import urlparse

import yaml


def validate_download_source(source: dict) -> None:
    """Validate even direct downloader calls on both POSIX and Windows."""
    filename = source.get("filename", "")
    if (not filename or filename in (".", "..") or Path(filename).name != filename
            or PureWindowsPath(filename).name != filename or ":" in filename
            or "/" in filename or "\\" in filename):
        raise ValueError(f"Unsafe filename: {filename!r}")
    parsed = urlparse(source.get("url", ""))
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Source URLs must be public HTTPS URLs without credentials")
    if not isinstance(source.get("expected_bytes"), int) or isinstance(source["expected_bytes"], bool) or source["expected_bytes"] <= 0:
        raise ValueError("expected_bytes must be a positive integer")
    digest = source.get("sha256")
    if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("sha256 must be 64 lower-case hex characters or null")


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected a mapping with schema_version: 1")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", config.get("dataset_id", "")):
        raise ValueError("dataset_id must contain only letters, digits, '_' or '-'")
    for name in ("patch_size", "stride"):
        value = config.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 3:
            raise ValueError(f"{name} must be an integer >= 3")
    if config["stride"] < config["patch_size"]:
        raise ValueError("This pilot requires stride >= patch_size (non-overlapping patches)")
    for name in ("resolution_m", "max_download_mb"):
        value = config.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    for name in ("min_valid_fraction", "min_land_fraction", "max_land_fraction"):
        value = config.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if config["min_land_fraction"] > config["max_land_fraction"]:
        raise ValueError("min_land_fraction exceeds max_land_fraction")
    for name in ("min_relief_m", "land_threshold_m"):
        value = config.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if config["min_relief_m"] < 0:
        raise ValueError("min_relief_m must be non-negative")
    paths = config.get("paths", {})
    for key in ("raw", "processed", "reports"):
        if not isinstance(paths.get(key), str) or not paths[key]:
            raise ValueError(f"paths.{key} is required")
    if len({str(Path(paths[k])) for k in ("raw", "processed", "reports")}) != 3:
        raise ValueError("raw, processed and reports must be different directories")
    sources = config.get("sources", [])
    if not sources:
        raise ValueError("At least one source is required")
    ids, filenames, urls, regions = set(), set(), {}, {}
    total = 0
    for source in sources:
        validate_download_source(source)
        source_id = source.get("id", "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", source_id) or source_id in ids:
            raise ValueError(f"Invalid or duplicate source id: {source_id!r}")
        ids.add(source_id)
        filename = source.get("filename", "")
        if not filename or Path(filename).name != filename or "\\" in filename or filename in filenames:
            raise ValueError(f"Unsafe or duplicate filename: {filename!r}")
        filenames.add(filename)
        parsed = urlparse(source.get("url", ""))
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Source URLs must be public HTTPS URLs without credentials")
        split = source.get("split")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        region = source.get("region")
        if not isinstance(region, str) or not region:
            raise ValueError("Each source requires a geographic region")
        if region in regions and regions[region] != split:
            raise ValueError(f"Geographic leakage: {region} occurs in multiple splits")
        regions[region] = split
        url = source["url"]
        if url in urls:
            raise ValueError("The same source URL must not occur twice")
        urls[url] = split
        if not source.get("crs", "").startswith("EPSG:"):
            raise ValueError("Each source needs an explicit projected target EPSG CRS")
        digest = source.get("sha256")
        if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("sha256 must be 64 lower-case hex characters or null")
        size = source.get("expected_bytes")
        if not isinstance(size, int) or size <= 0:
            raise ValueError("expected_bytes must be a positive integer")
        total += size
    if total > config["max_download_mb"] * 1024**2:
        raise ValueError("Configured sources exceed max_download_mb")
    if "train" not in regions.values():
        raise ValueError("A train region is required for training-only normalization")


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def resolve_path(root: Path, path: str) -> Path:
    target = Path(path).expanduser()
    return target.resolve() if target.is_absolute() else (root / target).resolve()
