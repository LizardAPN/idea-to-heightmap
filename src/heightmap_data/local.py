"""Offline, windowed preparation of local metric GeoTIFF terrain exports.

Local exports are grouped geographically before patching. Neighbouring source
files in one region are read as a logical mosaic, so a 1024 m patch can span
the seams between 1 km tiles. Nothing in this module downloads data.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from .download import sha256_file
from .geo import backend_name, iter_patch_windows, patch_geotransform, raster_bounds, slope_degrees

SPLITS = ("train", "val", "test")
METRE_UNITS = {"m", "meter", "meters", "metre", "metres"}
PIPELINE_VERSION = "local-geotiff-1"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _project_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Local dataset paths must stay in a dedicated directory inside the repository.")
    return path


def validate_local_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Local configuration must be a YAML mapping.")
    if config.get("schema_version") != 1 or config.get("source_type") != "local_geotiff":
        raise ValueError("Expected schema_version: 1 and source_type: local_geotiff.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("dataset_id", "")):
        raise ValueError("dataset_id must contain only ASCII letters, digits, '_' or '-'.")
    if config.get("data_kind") != "DTM":
        raise ValueError("Set data_kind: DTM after selecting the terrain/elevation product, not hillshade.")
    if not isinstance(config.get("target_crs"), str) or not config["target_crs"]:
        raise ValueError("target_crs must specify a projected metric CRS.")
    if config.get("height_units", "").lower() not in METRE_UNITS:
        raise ValueError("height_units must explicitly declare metres.")
    if not isinstance(config.get("vertical_datum"), str) or config["vertical_datum"].strip().lower() in {"", "unknown", "auto"}:
        raise ValueError("Declare the source vertical_datum from export metadata; it is not inferred.")
    for key in ("name", "source_url", "attribution"):
        if not config.get("license", {}).get(key):
            raise ValueError(f"license.{key} must document the selected data source.")
    for key in ("raw", "processed", "reports"):
        if not isinstance(config.get("paths", {}).get(key), str) or not config["paths"][key]:
            raise ValueError(f"paths.{key} is required.")
    for key in ("resolution_m", "split_buffer_m"):
        v = config.get(key)
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{key} must be a finite nonnegative number.")
    if config["resolution_m"] == 0:
        raise ValueError("resolution_m must be positive.")
    for key in ("patch_size", "stride"):
        if not isinstance(config.get(key), int) or isinstance(config[key], bool) or config[key] < 3:
            raise ValueError(f"{key} must be an integer >= 3.")
    if config["stride"] < config["patch_size"]:
        raise ValueError("Use non-overlapping patches: stride >= patch_size.")
    if config.get("resampling", "average") not in {"average", "bilinear"}:
        raise ValueError("resampling must be average or bilinear.")
    for key in ("min_valid_fraction", "min_land_fraction", "max_land_fraction"):
        v = config.get(key)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"{key} must be finite in [0,1].")
    if config["min_land_fraction"] > config["max_land_fraction"]:
        raise ValueError("min_land_fraction exceeds max_land_fraction.")
    for key in ("min_relief_m", "land_threshold_m"):
        if not isinstance(config.get(key), (int, float)) or not math.isfinite(config[key]):
            raise ValueError(f"{key} must be finite.")
    if config["min_relief_m"] < 0:
        raise ValueError("min_relief_m must be nonnegative.")
    for key in ("max_source_pixels", "max_projected_pixels", "max_region_pixels", "max_files"):
        value = config.get("limits", {}).get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"limits.{key} must be a positive integer.")
    if "max_native_region_pixels" in config["limits"]:
        value = config["limits"]["max_native_region_pixels"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("limits.max_native_region_pixels must be a positive integer.")
    cap = config["limits"].get("max_patches")
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 3):
        raise ValueError("limits.max_patches must be null or >=3; the smoke cap is divided across all splits.")


def _horizontal_wkt(wkt: str) -> str:
    """Extract a projected component without invoking a vertical transformation.

    WKT1/WKT2 compound CRSs may include NN2000. Only their horizontal component
    is used for XY reprojection; original heights are kept unchanged.
    """
    for token in ("PROJCRS[", "PROJCS["):
        start = wkt.find(token)
        if start < 0:
            continue
        depth, quoted = 0, False
        for i in range(start, len(wkt)):
            char = wkt[i]
            if char == '"':
                quoted = not quoted
            elif not quoted and char == "[":
                depth += 1
            elif not quoted and char == "]":
                depth -= 1
                if depth == 0:
                    return wkt[start:i + 1]
    raise ValueError("A projected horizontal CRS is required; geographic/unknown inputs are not accepted here.")


def _transform_bounds(bounds: list[float], source_wkt: str, destination: str) -> list[float]:
    os.environ["PROJ_NETWORK"] = "OFF"
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.Env(PROJ_NETWORK="OFF"):
            return list(transform_bounds(source_wkt, destination, *bounds, densify_pts=21))
    from osgeo import osr
    osr.UseExceptions()
    if hasattr(osr, "SetPROJEnableNetwork"):
        osr.SetPROJEnableNetwork(False)
    src, dst = osr.SpatialReference(), osr.SpatialReference()
    src.SetFromUserInput(source_wkt)
    dst.SetFromUserInput(destination)
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return list(osr.CoordinateTransformation(src, dst).TransformBounds(*bounds, 21))


def _metric_crs(value: str) -> str:
    if backend_name() == "rasterio":
        from rasterio.crs import CRS
        crs = CRS.from_user_input(value)
        if not crs.is_projected or not math.isclose(crs.linear_units_factor[1], 1.0):
            raise ValueError("Horizontal CRS must be projected in metres.")
        return crs.to_wkt()
    from osgeo import osr
    osr.UseExceptions()
    crs = osr.SpatialReference()
    crs.SetFromUserInput(value)
    if not crs.IsProjected() or not math.isclose(crs.GetLinearUnits(), 1.0):
        raise ValueError("Horizontal CRS must be projected in metres.")
    return crs.ExportToWkt()


def _aligned_grid(bounds: list[float], resolution: float, limit: int) -> dict:
    if not all(math.isfinite(v) for v in bounds):
        raise ValueError("Coordinate transformation produced invalid bounds.")
    xmin, ymin = [math.floor(v / resolution) * resolution for v in bounds[:2]]
    xmax, ymax = [math.ceil(v / resolution) * resolution for v in bounds[2:]]
    width, height = int(round((xmax - xmin) / resolution)), int(round((ymax - ymin) / resolution))
    if min(width, height) < 1 or width * height > limit:
        raise ValueError(f"Grid {width}x{height} exceeds configured pixel limit {limit}; select a smaller geographic export/region.")
    return {"geotransform": [xmin, resolution, 0.0, ymax, 0.0, -resolution],
            "width": width, "height": height, "bounds": [xmin, ymin, xmax, ymax]}


def _inspect_file(path: Path, root: Path, config: dict) -> dict:
    if any(token in path.stem.lower() for token in ("hillshade", "skyggerelieff", "helning", "orthophoto")):
        raise ValueError(f"{path.name} looks like a rendered/derived map. Export numeric DTM GeoTIFF instead.")
    if backend_name() == "rasterio":
        import rasterio
        with rasterio.open(path, driver="GTiff") as src:
            count, width, height = src.count, src.width, src.height
            wkt = src.crs.to_wkt() if src.crs else ""
            dtype, gt, nodata = src.dtypes[0], list(src.transform.to_gdal()), src.nodata
            unit, scale, offset = src.units[0] or "", src.scales[0], src.offsets[0]
            dependencies, tags = list(src.files), src.tags()
    else:
        from osgeo import gdal
        gdal.UseExceptions()
        src = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_READONLY, allowed_drivers=["GTiff"])
        if src is None:
            raise ValueError(f"Cannot open GeoTIFF: {path}")
        count, width, height = src.RasterCount, src.RasterXSize, src.RasterYSize
        if count < 1:
            raise ValueError(f"No raster band: {path}")
        band = src.GetRasterBand(1)
        wkt, gt, nodata = src.GetProjection(), list(src.GetGeoTransform()), band.GetNoDataValue()
        dtype = gdal.GetDataTypeName(band.DataType).lower()
        unit, scale, offset = band.GetUnitType(), band.GetScale(), band.GetOffset()
        dependencies, tags = src.GetFileList() or [str(path)], src.GetMetadata()
        src = None
    if count != 1 or dtype.lower() in {"byte", "uint8", "int8"} or "complex" in dtype.lower() or dtype.lower().startswith(("cfloat", "cint")):
        raise ValueError(f"{path.name}: expected one numeric elevation band with >=16-bit precision, not RGB/8-bit hillshade.")
    if width * height > config["limits"]["max_source_pixels"]:
        raise ValueError(f"{path.name}: source exceeds limits.max_source_pixels; export smaller tiles.")
    if scale not in (None, 1.0) or offset not in (None, 0.0):
        raise ValueError(f"{path.name}: packed scale/offset heights must be unpacked to physical metres first.")
    if unit and unit.lower() not in METRE_UNITS:
        raise ValueError(f"{path.name}: vertical band unit is {unit!r}, expected metres.")
    horizontal_wkt = _metric_crs(_horizontal_wkt(wkt))
    stated = config["vertical_datum"].replace(" ", "").upper()
    metadata_text = (wkt + " " + json.dumps(tags)).replace(" ", "").upper()
    detected = [name for name in ("NN2000", "NN1954", "EGM2008", "EGM96") if name in metadata_text]
    stated_family = next((name for name in ("NN2000", "NN1954", "EGM2008", "EGM96") if stated == name or stated.startswith(name + ":")), stated)
    if detected and any(name != stated_family for name in detected):
        raise ValueError(f"{path.name}: vertical datum metadata {detected} conflicts with declared {stated}.")
    realizations = set(re.findall(r"NN2000[:_-]?(2018|2025)", metadata_text))
    if realizations and (len(realizations) != 1 or stated != "NN2000:" + next(iter(realizations))):
        raise ValueError(f"{path.name}: metadata declares NN2000 realization {sorted(realizations)}; declare exactly NN2000:2018 or NN2000:2025 and do not mix realizations.")
    datum_status = "metadata_match" if detected else "declared_by_user_not_verified_in_file"
    if stated.startswith("NN2000:") and detected and not realizations:
        datum_status = "metadata_family_match_realization_unverified"
    source_bounds = raster_bounds(gt, width, height)
    target_bounds = _transform_bounds(source_bounds, horizontal_wkt, config["target_crs"])
    grid = _aligned_grid(target_bounds, config["resolution_m"], config["limits"]["max_projected_pixels"])
    file_hashes = {}
    for dependency in sorted(set(dependencies)):
        item = Path(dependency).resolve()
        if not item.is_relative_to(root):
            raise ValueError(f"Raster dependency outside repository: {item}")
        file_hashes[item.relative_to(root).as_posix()] = sha256_file(item)
    return {"width": width, "height": height, "dtype": dtype, "source_crs_wkt": horizontal_wkt,
            "source_geotransform": gt, "source_bounds": source_bounds,
            "source_bounds_wgs84": _transform_bounds(source_bounds, horizontal_wkt, "EPSG:4326"),
            "projected": grid, "native_pixel_size": [math.hypot(gt[1], gt[4]), math.hypot(gt[2], gt[5])],
            "nodata": float(nodata) if nodata is not None and math.isfinite(nodata) else None,
            "has_nodata_metadata": nodata is not None,
            "height_units": "m", "height_units_metadata": unit or None,
            "vertical_datum": config["vertical_datum"],
            "vertical_datum_status": datum_status,
            "source_sha256": file_hashes[path.resolve().relative_to(root).as_posix()], "dependency_hashes": file_hashes,
            "source_fingerprint": _digest(file_hashes)}


def _box_distance(a: list[float], b: list[float]) -> float:
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def _same_crs(left: str, right: str) -> bool:
    if backend_name() == "rasterio":
        from rasterio.crs import CRS
        return CRS.from_wkt(left) == CRS.from_wkt(right)
    from osgeo import osr
    a, b = osr.SpatialReference(), osr.SpatialReference()
    a.ImportFromWkt(left)
    b.ImportFromWkt(right)
    return bool(a.IsSame(b))


def _native_layout(files: list[dict], config: dict) -> dict:
    """Place same-region tiles on their shared native pixel lattice.

    Mosaic before reprojection: otherwise separately averaged source edges can
    produce discontinuities after rotating UTM32/35 tiles onto UTM33.
    """
    first = files[0]
    gt = first["source_geotransform"]
    matrix = np.array([[gt[1], gt[2]], [gt[4], gt[5]]], dtype=np.float64)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Invalid/singular source pixel transform.")
    inverse = np.linalg.inv(matrix)
    offsets = {}
    for source in files:
        other = source["source_geotransform"]
        transform = np.array([[other[1], other[2]], [other[4], other[5]]])
        if not _same_crs(first["source_crs_wkt"], source["source_crs_wkt"]) or not np.allclose(matrix, transform, rtol=0, atol=1e-8):
            raise ValueError("Files inside one region must share the same native CRS and pixel resolution/orientation; export that region on one common grid.")
        offset = inverse @ np.array([other[0] - gt[0], other[3] - gt[3]])
        if not np.allclose(offset, np.rint(offset), rtol=0, atol=1e-5):
            raise ValueError("Source tiles within a region are not aligned to one native pixel grid; re-export on a common grid.")
        offsets[source["id"]] = [int(round(offset[0])), int(round(offset[1]))]
    left = min(position[0] for position in offsets.values()) - 2
    top = min(position[1] for position in offsets.values()) - 2
    right = max(offsets[source["id"]][0] + source["width"] for source in files) + 2
    bottom = max(offsets[source["id"]][1] + source["height"] for source in files) + 2
    width, height = right - left, bottom - top
    limit = config["limits"].get("max_native_region_pixels", config["limits"]["max_source_pixels"] * config["limits"]["max_files"])
    if width * height > limit or max(width, height) >= 2**31:
        raise ValueError(f"Native region mosaic {width}x{height} exceeds native pixel limit {limit}; select a smaller region.")
    origin = np.array([gt[0], gt[3]]) + matrix @ np.array([left, top])
    return {"width": width, "height": height,
            "geotransform": [float(origin[0]), gt[1], gt[2], float(origin[1]), gt[4], gt[5]],
            "offsets": {key: [value[0] - left, value[1] - top] for key, value in offsets.items()}}


def _regions(sources: list[dict], config: dict) -> list[dict]:
    groups = defaultdict(list)
    for source in sources:
        groups[(source["split"], source["region"])].append(source)
    result = []
    for split in SPLITS:
        for (group_split, name), files in sorted(groups.items()):
            if group_split != split:
                continue
            bounds = [min(f["projected"]["bounds"][i] for f in files) for i in (0, 1)]
            bounds += [max(f["projected"]["bounds"][i] for f in files) for i in (2, 3)]
            grid = _aligned_grid(bounds, config["resolution_m"], config["limits"]["max_region_pixels"])
            native = _native_layout(files, config)
            wgs = _transform_bounds(grid["bounds"], config["target_crs"], "EPSG:4326")
            result.append({"id": "region_" + hashlib.sha256(name.encode()).hexdigest()[:16],
                           "region": name, "split": split, "files": files, "projected": grid,
                           "native_mosaic": {key: value for key, value in native.items() if key != "offsets"},
                           "source_bounds_wgs84": wgs,
                           "source_sha256": _digest({s["path"]: s["source_fingerprint"] for s in files})})
    for i, a in enumerate(result):
        for b in result[i + 1:]:
            ab, bb = a["projected"]["bounds"], b["projected"]["bounds"]
            overlap = min(ab[2], bb[2]) > max(ab[0], bb[0]) and min(ab[3], bb[3]) > max(ab[1], bb[1])
            if a["split"] != b["split"] and (overlap or _box_distance(ab, bb) < config["split_buffer_m"]):
                raise ValueError(f"Geographic split leakage: {a['region']} and {b['region']} overlap or are closer than split_buffer_m={config['split_buffer_m']}.")
            if a["split"] == b["split"] and overlap:
                raise ValueError(f"Regions {a['region']} and {b['region']} overlap; put neighbouring exports into one region directory.")
    return result


def inspect_local_sources(config: dict, root: Path) -> list[dict]:
    """Validate layout, local metadata, checksums and geographic split buffers.

    No raster is read in full, no output is written, and no network is used.
    A missing datum in the TIFF is labelled unverified, never guessed.
    """
    validate_local_config(config)
    root = Path(root).resolve()
    raw = _project_path(root, config["paths"]["raw"])
    _metric_crs(config["target_crs"])
    if not raw.is_dir():
        raise FileNotFoundError(f"No local DEM data at {raw}. Put exported DTM GeoTIFF files under train/region, val/region, test/region.")
    unsupported = [p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in {".las", ".laz"}]
    if unsupported:
        raise ValueError(f"Found point-cloud data ({unsupported[0].name}). Export numeric DTM GeoTIFF, not LAZ/LAS.")
    sources, region_splits, source_hashes = [], {}, {}
    candidates = sorted(p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
    if len(candidates) > config["limits"]["max_files"]:
        raise ValueError("Too many source files; increase limits.max_files intentionally or use a smaller export.")
    for path in candidates:
        relative = path.relative_to(raw)
        if len(relative.parts) < 3 or relative.parts[0] not in SPLITS:
            raise ValueError(f"Expected raw/{{train,val,test}}/{{region}}/**/*.tif, got {relative}.")
        split, name = relative.parts[:2]
        normalized_name = name.casefold()
        if normalized_name in region_splits and region_splits[normalized_name] != split:
            raise ValueError(f"Region {name!r} occurs in multiple splits.")
        region_splits[normalized_name] = split
        if not path.resolve().is_relative_to(raw):
            raise ValueError(f"Source symlink leaves the raw data directory: {path}")
        metadata = _inspect_file(path, root, config)
        digest = metadata["source_sha256"]
        if digest in source_hashes:
            raise ValueError(f"Duplicate GeoTIFF bytes in {path.name} and {source_hashes[digest]}.")
        source_hashes[digest] = relative.as_posix()
        project_relative = path.relative_to(root).as_posix()
        sources.append({"id": "tile_" + hashlib.sha256(project_relative.encode()).hexdigest()[:16],
                        "path": project_relative, "region": name, "split": split, **metadata})
    missing = set(SPLITS) - {source["split"] for source in sources}
    if missing:
        raise ValueError(f"Missing GeoTIFF files for splits: {', '.join(sorted(missing))}. Each needs a separate geographic region; do not randomly split adjacent tiles.")
    _regions(sources, config)
    return sources


def _windows(width: int, height: int, step: int = 512):
    for row in range(0, height, step):
        for col in range(0, width, step):
            yield row, col, min(step, height - row), min(step, width - col)


@contextmanager
def _bounded_raster_cache():
    """Limit the GDAL block cache as well as each warp's separate memory budget."""
    if backend_name() == "rasterio":
        import rasterio
        with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, PROJ_NETWORK="OFF"):
            yield
    else:
        from osgeo import gdal
        previous = gdal.GetCacheMax()
        gdal.SetCacheMax(64 * 1024 * 1024)
        try:
            yield
        finally:
            gdal.SetCacheMax(previous)


def _region_vrt(region: dict, config: dict, root: Path, staging: Path) -> dict:
    """Create a tiny VRT description; terrain pixels remain in original TIFFs.

    A two-pixel invalid frame makes resampled validity conservative at the
    outer footprint. Adjacent native tiles share interpolation support.
    """
    files = region["files"]
    layout = _native_layout(files, config)
    vrt = ET.Element("VRTDataset", rasterXSize=str(layout["width"]), rasterYSize=str(layout["height"]))
    ET.SubElement(vrt, "SRS").text = files[0]["source_crs_wkt"]
    ET.SubElement(vrt, "GeoTransform").text = ",".join(str(value) for value in layout["geotransform"])
    band = ET.SubElement(vrt, "VRTRasterBand", dataType="Float32", band="1")
    ET.SubElement(band, "NoDataValue").text = "nan"
    ET.SubElement(band, "UnitType").text = "m"
    # Last valid VRT source wins, hence reverse sorted order for first-source priority.
    for source in reversed(files):
        item = ET.SubElement(band, "ComplexSource")
        ET.SubElement(item, "SourceFilename", relativeToVRT="0").text = (root / source["path"]).as_posix()
        ET.SubElement(item, "SourceBand").text = "1"
        ET.SubElement(item, "SrcRect", xOff="0", yOff="0", xSize=str(source["width"]), ySize=str(source["height"]))
        xoff, yoff = layout["offsets"][source["id"]]
        ET.SubElement(item, "DstRect", xOff=str(xoff), yOff=str(yoff), xSize=str(source["width"]), ySize=str(source["height"]))
        ET.SubElement(item, "UseMaskBand").text = "true"
        if source["has_nodata_metadata"]:
            ET.SubElement(item, "NODATA").text = str(source["nodata"]) if source["nodata"] is not None else "nan"
    path = staging / "_work" / f"{region['id']}.vrt"
    ET.ElementTree(vrt).write(path, encoding="utf-8", xml_declaration=True)
    return {"id": region["id"], "path": path.relative_to(root).as_posix(),
            "width": layout["width"], "height": layout["height"], "source_geotransform": layout["geotransform"],
            "source_crs_wkt": files[0]["source_crs_wkt"], "projected": region["projected"]}


def _project_source(source: dict, config: dict, root: Path, staging: Path) -> dict:
    """Write bounded-memory projected height and fractional validity rasters."""
    raw = root / source["path"]
    height_path, coverage_path = (staging / "projected" / f"{source['id']}_{kind}.tif" for kind in ("height", "coverage"))
    mask_path = staging / "_work" / f"{source['id']}_mask.tif"
    grid = source["projected"]
    resampling = config.get("resampling", "average")
    valid_count = 0
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.transform import Affine
        from rasterio.vrt import WarpedVRT
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        with rasterio.Env(PROJ_NETWORK="OFF"), rasterio.open(raw) as src:
            profile = {"driver": "GTiff", "count": 1, "width": src.width, "height": src.height,
                       "dtype": "uint8", "transform": src.transform, "crs": source["source_crs_wkt"],
                       "compress": "deflate", "tiled": True}
            with rasterio.open(mask_path, "w", **profile) as mask:
                for row, col, h, w in _windows(src.width, src.height):
                    window = Window(col, row, w, h)
                    data = src.read(1, window=window)
                    valid = (src.read_masks(1, window=window) != 0) & np.isfinite(data)
                    valid_count += int(valid.sum())
                    mask.write(valid.astype(np.uint8), 1, window=window)
            dst_profile = {**profile, "width": grid["width"], "height": grid["height"], "dtype": "float32",
                           "transform": Affine.from_gdal(*grid["geotransform"]), "crs": config["target_crs"], "predictor": 3}
            for input_path, output_path, missing in [(raw, height_path, np.nan), (mask_path, coverage_path, -1.0)]:
                with rasterio.open(input_path) as input_ds:
                    with WarpedVRT(input_ds, src_crs=source["source_crs_wkt"], crs=config["target_crs"],
                                   transform=dst_profile["transform"], width=grid["width"], height=grid["height"],
                                   dtype="float32", nodata=missing, resampling=getattr(Resampling, resampling),
                                   warp_mem_limit=64, warp_extras={"APPLY_VERTICAL_SHIFT": "NO"}) as vrt:
                        with rasterio.open(output_path, "w", nodata=missing, **dst_profile) as dest:
                            for row, col, h, w in _windows(grid["width"], grid["height"]):
                                window = Window(col, row, w, h)
                                dest.write(vrt.read(1, window=window), 1, window=window)
                            if output_path == height_path:
                                dest.set_band_unit(1, "m")
    else:
        from osgeo import gdal
        gdal.UseExceptions()
        src = gdal.Open(str(raw), gdal.GA_ReadOnly)
        band = src.GetRasterBand(1)
        mask = gdal.GetDriverByName("GTiff").Create(str(mask_path), src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Byte,
                                                    options=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"])
        mask.SetProjection(source["source_crs_wkt"])
        mask.SetGeoTransform(source["source_geotransform"])
        for row, col, h, w in _windows(src.RasterXSize, src.RasterYSize):
            data = band.ReadAsArray(col, row, w, h)
            valid = (band.GetMaskBand().ReadAsArray(col, row, w, h) != 0) & np.isfinite(data)
            valid_count += int(valid.sum())
            mask.GetRasterBand(1).WriteArray(valid.astype(np.uint8), col, row)
        mask.FlushCache()
        mask = src = None
        for input_path, output_path, missing in [(raw, height_path, float("nan")), (mask_path, coverage_path, -1.0)]:
            dest = gdal.Warp(str(output_path), str(input_path), options=["-novshift"], format="GTiff",
                             srcSRS=source["source_crs_wkt"], dstSRS=config["target_crs"],
                             outputBounds=grid["bounds"], width=grid["width"], height=grid["height"],
                             outputType=gdal.GDT_Float32, dstNodata=missing, resampleAlg=resampling,
                             warpMemoryLimit=64 * 1024 * 1024, warpOptions=["NUM_THREADS=1"],
                             creationOptions=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BIGTIFF=IF_SAFER"])
            if output_path == height_path:
                dest.GetRasterBand(1).SetUnitType("m")
            dest.FlushCache()
            dest = None
    if not valid_count:
        raise ValueError(f"No valid finite elevation cells in {source['path']}.")
    return {**source, "valid_source_pixels": valid_count,
            "height_path": height_path, "coverage_path": coverage_path}


def _read_window(path: Path, row: int, col: int, height: int, width: int) -> np.ndarray:
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(path) as src:
            return src.read(1, window=Window(col, row, width, height)).astype(np.float32)
    from osgeo import gdal
    src = gdal.Open(str(path), gdal.GA_ReadOnly)
    result = src.GetRasterBand(1).ReadAsArray(col, row, width, height).astype(np.float32)
    src = None
    return result


def _mosaic_window(region: dict, projected: dict, row: int, col: int, size: int,
                   resolution: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read one square window plus caller-specified halo, merging valid cells."""
    result = np.full((size, size), np.nan, dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)
    region_gt = region["projected"]["geotransform"]
    used = []
    for original in region["files"]:
        source = projected[original["id"]]
        grid = source["projected"]
        gt = grid["geotransform"]
        source_row = int(round((region_gt[3] - gt[3]) / resolution))
        source_col = int(round((gt[0] - region_gt[0]) / resolution))
        top, left = max(row, source_row), max(col, source_col)
        bottom, right = min(row + size, source_row + grid["height"]), min(col + size, source_col + grid["width"])
        if top >= bottom or left >= right:
            continue
        args = (top - source_row, left - source_col, bottom - top, right - left)
        heights = _read_window(source["height_path"], *args)
        coverage = _read_window(source["coverage_path"], *args)
        target_slice = (slice(top - row, bottom - row), slice(left - col, right - col))
        known = np.isfinite(heights) & (coverage >= 1 - 1e-6) & ~valid[target_slice]
        if known.any():
            result[target_slice][known] = heights[known]
            valid[target_slice][known] = True
            used.append(source["id"])
    return result, valid, used


def _cache_result(output: Path, config_hash: str, source_hashes: dict) -> dict | None:
    state_path = output / "prepare_metadata.json"
    if not state_path.exists():
        raise FileExistsError("Processed directory exists without completed local metadata; use a new dataset path or --force.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (not state.get("completed") or state.get("pipeline_version") != PIPELINE_VERSION
            or state.get("config_sha256") != config_hash or state.get("source_hashes") != source_hashes):
        raise FileExistsError("Local inputs/configuration changed; choose a new dataset_id/path or explicitly rebuild with --force.")
    for name, checksum in state["output_hashes"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or not path.is_file() or sha256_file(path) != checksum:
            raise ValueError(f"Prepared output missing/changed: {name}")
    return dict(json.loads((output / "summary.json").read_text(encoding="utf-8")), reused=True)


def prepare_local_dataset(config: dict, root: Path, force: bool = False) -> dict:
    """Build local region mosaics and the common heightmap dataset contract."""
    root = Path(root).resolve()
    sources = inspect_local_sources(config, root)
    regions = _regions(sources, config)
    raw, output = [_project_path(root, config["paths"][key]) for key in ("raw", "processed")]
    if raw == output or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Raw and processed directories must be separate, non-nested directories.")
    source_hashes = {source["path"]: source["source_fingerprint"] for source in sources}
    config_hash = _digest(config)
    if output.exists() and not force:
        return _cache_result(output, config_hash, source_hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    for directory in ("patches", "projected", "_work"):
        (staging / directory).mkdir()
    size, stride, resolution = config["patch_size"], config["stride"], float(config["resolution_m"])
    cap = config["limits"].get("max_patches")
    quotas = {split: None if cap is None else cap // 3 + int(i < cap % 3) for i, split in enumerate(SPLITS)}
    counts, rejected, region_summaries, records, geometry_splits = Counter(), Counter(), [], [], {}
    train_n, train_mean, train_m2 = 0, 0.0, 0.0
    train_sources = set()
    try:
        virtual_sources = {region["id"]: _region_vrt(region, config, root, staging) for region in regions}
        with _bounded_raster_cache():
            projected = {key: _project_source(source, config, root, staging) for key, source in virtual_sources.items()}
        for region in regions:
            split, region_id = region["split"], region["id"]
            local_counts, candidates, visited = Counter(), 0, 0
            shape = (region["projected"]["height"], region["projected"]["width"])
            total_candidates = max(0, (shape[0] - size) // stride + 1) * max(0, (shape[1] - size) // stride + 1)
            for row, col in iter_patch_windows(shape, size, stride):
                if quotas[split] is not None and counts[split] >= quotas[split]:
                    break
                visited += 1
                read_region = {**region, "files": [virtual_sources[region_id]]}
                height_halo, valid_halo, _ = _mosaic_window(read_region, projected, row - 1, col - 1, size + 2, resolution)
                window_gt = patch_geotransform(region["projected"]["geotransform"], row - 1, col - 1)
                window_bounds = raster_bounds(window_gt, size + 2, size + 2)
                used = [source["id"] for source in region["files"] if _box_distance(window_bounds, source["projected"]["bounds"]) == 0]
                heights, valid = height_halo[1:-1, 1:-1].copy(), valid_halo[1:-1, 1:-1].copy()
                candidates += 1
                if not valid.any() or float(valid.mean()) + 1e-12 < config["min_valid_fraction"]:
                    local_counts["insufficient_valid"] += 1
                    continue
                land = valid & (heights > config["land_threshold_m"])
                land_fraction = float(land.sum() / valid.sum())
                if not config["min_land_fraction"] <= land_fraction <= config["max_land_fraction"]:
                    local_counts["land_fraction"] += 1
                    continue
                pixels = heights[valid].astype(np.float64)
                relief = float(np.ptp(pixels))
                if relief < config["min_relief_m"]:
                    local_counts["low_relief"] += 1
                    continue
                slope = slope_degrees(height_halo, valid_halo, resolution)[1:-1, 1:-1].copy()
                finite_slopes = slope[np.isfinite(slope)]
                canonical = np.where(valid, heights, 0).astype("<f4")
                canonical[canonical == 0] = 0
                geometry_hash = hashlib.sha256(canonical.tobytes() + valid.astype(np.uint8).tobytes()).hexdigest()
                if geometry_hash in geometry_splits and geometry_splits[geometry_hash] != split:
                    raise ValueError("Identical height patches occur across splits; inspect duplicated/flat exports.")
                geometry_splits[geometry_hash] = split
                patch_id = f"{region_id}_r{row:07d}_c{col:07d}"
                path = f"patches/{patch_id}.npz"
                gt = patch_geotransform(region["projected"]["geotransform"], row, col)
                record = {
                    "patch_id": patch_id, "path": path, "source_id": region_id, "region": region["region"], "split": split,
                    "row": row, "col": col, "height": size, "width": size, "resolution_m": resolution,
                    "valid_fraction": float(valid.mean()), "land_fraction": land_fraction,
                    "height_min_m": float(pixels.min()), "height_max_m": float(pixels.max()),
                    "height_mean_m": float(pixels.mean()), "height_std_m": float(pixels.std()), "relief_m": relief,
                    "slope_mean_deg": float(finite_slopes.mean()) if finite_slopes.size else None,
                    "slope_p95_deg": float(np.percentile(finite_slopes, 95)) if finite_slopes.size else None,
                    "crs": config["target_crs"], "geotransform": gt, "bounds_m": raster_bounds(gt, size, size),
                    "source_bounds_wgs84": region["source_bounds_wgs84"], "source_sha256": region["source_sha256"],
                    "source_digest_kind": "region_dependency_manifest_sha256", "contributing_source_ids": used,
                    "contributing_sources_definition": "source bounding boxes intersecting the patch plus one-pixel slope halo",
                    "height_sha256": geometry_hash, "geometry_sha256": geometry_hash,
                    "height_unit": "m", "vertical_datum": config["vertical_datum"],
                    "land_proxy_definition": f"valid & height_m > {config['land_threshold_m']}; not a water mask",
                    "pixel_convention": "north-up pixel centres; geotransform references outer cell corner",
                }
                np.savez_compressed(staging / path, height_m=heights[None], valid_mask=valid[None],
                                    land_proxy=land[None], slope_deg=slope[None],
                                    metadata=np.asarray(json.dumps(record, ensure_ascii=False, allow_nan=False)))
                record["sha256"] = sha256_file(staging / path)
                records.append(record)
                counts[split] += 1
                local_counts["accepted"] += 1
                if split == "train":
                    n, mean = pixels.size, float(pixels.mean())
                    delta, combined = mean - train_mean, train_n + n
                    train_m2 += float(np.sum((pixels - mean)**2)) + delta**2 * train_n * n / combined
                    train_mean += delta * n / combined
                    train_n = combined
                    train_sources.add(region_id)
            skipped = total_candidates - visited
            if skipped:
                local_counts["not_visited_due_to_explicit_smoke_cap"] = skipped
            rejected.update({key: value for key, value in local_counts.items() if key != "accepted"})
            region_summaries.append({key: value for key, value in region.items() if key != "files"} |
                                    {"file_ids": [f["id"] for f in region["files"]], "candidates": candidates,
                                     "full_grid_candidates": total_candidates, "counts": dict(local_counts)})
        missing = [split for split in SPLITS if counts[split] == 0]
        if missing:
            raise ValueError(f"No accepted patches for {missing}; check tile coverage, region size, nodata and filters. No ready dataset was published.")
        std = math.sqrt(train_m2 / train_n)
        if not math.isfinite(std) or std < 1e-6:
            raise ValueError("Training elevations have zero/invalid variance.")
        normalization = {"method": "train_global_zscore", "split": "train", "mean_m": train_mean, "std_m": std,
                         "pixel_count": train_n, "count": train_n, "source_ids": sorted(train_sources),
                         "formula": "(height_m - mean_m) / std_m; retain valid_mask",
                         "inverse": "height_m = normalized * std_m + mean_m",
                         "weighting": "valid cells in accepted, non-overlapping training region mosaics"}
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        scalar_keys = [key for key, value in records[0].items() if not isinstance(value, (dict, list))]
        with (staging / "patches.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=scalar_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        summary = {"schema_version": 1, "dataset_id": config["dataset_id"], "created_utc": datetime.now(timezone.utc).isoformat(),
                   "source_type": "local_geotiff", "product": config["data_kind"], "backend": backend_name(),
                   "total_patches": len(records), "split_counts": dict(counts), "rejected": dict(rejected),
                   "resolution_m": resolution, "patch_size": size, "stride": stride,
                   "patch_footprint_m": size * resolution, "patch_sample_span_m": (size - 1) * resolution,
                   "vertical_datum": config["vertical_datum"], "vertical_transform_applied": False,
                   "sources": region_summaries, "raw_sources": sources, "normalization": normalization,
                   "split_buffer_m": config["split_buffer_m"], "license": config["license"],
                   "smoke_cap": cap, "smoke_split_quotas": quotas,
                   "truncated_by_explicit_cap": bool(rejected["not_visited_due_to_explicit_smoke_cap"]),
                   "overlap_policy": "first valid source in sorted relative-path order within each region",
                   "scope": "Terrain fragments; not whole islands or paired image-to-heightmap observations",
                   "incomplete_edge_windows": "omitted without height padding; not included in candidate counts",
                   "land_proxy_warning": "Elevation threshold is not an authoritative water/shoreline mask."}
        _write_json(staging / "normalization.json", normalization)
        _write_json(staging / "summary.json", summary)
        _write_json(staging / "sources.json", {"raw_sources": sources, "regions": region_summaries})
        _write_json(staging / "config.snapshot.json", config)
        for source in sources:
            for path, expected in source["dependency_hashes"].items():
                if sha256_file(root / path) != expected:
                    raise ValueError(f"Raw input changed during preparation: {path}. Rerun after the export is complete.")
        shutil.rmtree(staging / "_work")  # Only this run's disposable generated validity masks, never raw files.
        output_hashes = {path.relative_to(staging).as_posix(): sha256_file(path)
                         for path in sorted(staging.rglob("*")) if path.is_file()}
        _write_json(staging / "prepare_metadata.json", {"completed": True, "pipeline_version": PIPELINE_VERSION,
                                                       "config_sha256": config_hash, "source_hashes": source_hashes,
                                                       "output_hashes": output_hashes})
        if output.exists():
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output.rename(output.with_name(output.name + ".backup-" + suffix))
        staging.rename(output)
        return summary
    except Exception as exc:
        _write_json(staging / "FAILED.json", {"error": str(exc), "type": type(exc).__name__})
        raise
