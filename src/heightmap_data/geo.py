"""Small geospatial adapter: Rasterio first, installed GDAL Python as fallback.

Heights retain their source vertical datum. Reprojection only changes the horizontal
grid; it neither estimates bathymetry nor converts a DSM into bare-earth terrain.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import numpy as np

NODATA = -9999.0


def backend_name() -> str:
    try:
        import rasterio  # noqa: F401
        return "rasterio"
    except ImportError:
        try:
            from osgeo import gdal  # noqa: F401
            return "gdal"
        except ImportError as exc:
            raise ImportError("Install Rasterio in your Python environment, or use Python with GDAL bindings.") from exc


def _bounds(gt: tuple, width: int, height: int) -> list[float]:
    points = [(gt[0] + x * gt[1] + y * gt[2], gt[3] + x * gt[4] + y * gt[5])
              for x, y in [(0, 0), (width, 0), (0, height), (width, height)]]
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def read_raster(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read one numeric band; return metres, validity, serializable georeferencing.

    Zero elevation is valid unless the file itself explicitly marks it as nodata.
    """
    path = Path(path)
    if backend_name() == "rasterio":
        import rasterio
        with rasterio.open(path) as src:
            if src.count != 1 or src.crs is None:
                raise ValueError(f"Expected a single georeferenced DEM band: {path}")
            values = src.read(1).astype(np.float32)
            valid = src.read_masks(1) != 0
            nodata = src.nodata
            gt = src.transform.to_gdal()
            crs = src.crs.to_string()
            epsg = src.crs.to_epsg()
            unit = src.units[0] if src.units else None
            scale, offset = src.scales[0], src.offsets[0]
    else:
        from osgeo import gdal, osr
        gdal.UseExceptions()
        osr.UseExceptions()
        src = gdal.Open(str(path), gdal.GA_ReadOnly)
        if src is None or src.RasterCount != 1 or not src.GetProjection():
            raise ValueError(f"Expected a single georeferenced DEM band: {path}")
        band = src.GetRasterBand(1)
        values = band.ReadAsArray().astype(np.float32)
        valid = band.GetMaskBand().ReadAsArray() != 0
        nodata = band.GetNoDataValue()
        gt = src.GetGeoTransform()
        srs = osr.SpatialReference(wkt=src.GetProjection())
        authority = srs.GetAuthorityCode(None)
        epsg = int(authority) if authority else None
        crs = f"EPSG:{epsg}" if epsg else srs.ExportToWkt()
        unit = band.GetUnitType()
        scale, offset = band.GetScale(), band.GetOffset()
        src = None
    if scale not in (None, 1.0) or offset not in (None, 0.0):
        raise ValueError("Packed height bands with scale/offset are not supported; unpack to metres first.")
    if unit and unit.lower() not in {"m", "meter", "meters", "metre", "metres"}:
        raise ValueError(f"Height band unit must be metres, got {unit!r}")
    valid &= np.isfinite(values)
    if nodata is not None and np.isfinite(nodata):
        valid &= values != nodata
    if not valid.any():
        raise ValueError(f"DEM has no valid height samples: {path}")
    values[~valid] = np.nan
    return values, valid, {
        "crs": crs, "epsg": epsg, "geotransform": list(gt),
        "width": values.shape[1], "height": values.shape[0],
        "bounds": _bounds(gt, values.shape[1], values.shape[0]),
        "nodata": float(nodata) if nodata is not None and np.isfinite(nodata) else None,
        "height_unit": "m", "backend": backend_name(),
    }


def _target_grid(bounds_wgs84: list[float], dst_crs: str, resolution_m: float):
    if len(bounds_wgs84) != 4 or not all(math.isfinite(float(v)) for v in bounds_wgs84):
        raise ValueError("Bounds must have four finite WGS84 coordinates.")
    west, south, east, north = map(float, bounds_wgs84)
    if not (-180 <= west < east <= 180 and -90 < south < north < 90):
        raise ValueError("Expected non-wrapping WGS84 bounds (west, south, east, north).")
    if backend_name() == "rasterio":
        from rasterio.crs import CRS
        from rasterio.warp import transform_bounds
        target = CRS.from_user_input(dst_crs)
        if not target.is_projected or not math.isclose(target.linear_units_factor[1], 1.0):
            raise ValueError("Destination CRS must be projected with metre units.")
        bounds = transform_bounds("EPSG:4326", target, west, south, east, north, densify_pts=21)
    else:
        from osgeo import osr
        osr.UseExceptions()
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.SetFromUserInput("EPSG:4326")
        target.SetFromUserInput(dst_crs)
        if not target.IsProjected() or not math.isclose(target.GetLinearUnits(), 1.0):
            raise ValueError("Destination CRS must be projected with metre units.")
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        bounds = osr.CoordinateTransformation(source, target).TransformBounds(west, south, east, north, 21)
    xmin, ymin = [math.floor(v / resolution_m) * resolution_m for v in bounds[:2]]
    xmax, ymax = [math.ceil(v / resolution_m) * resolution_m for v in bounds[2:]]
    width = int(round((xmax - xmin) / resolution_m))
    height = int(round((ymax - ymin) / resolution_m))
    if width < 2 or height < 2 or width * height > 50_000_000:
        raise ValueError(f"Projected grid size {width} x {height} is outside safe bounds (50M pixels max).")
    return (xmin, resolution_m, 0.0, ymax, 0.0, -resolution_m), width, height


def reproject_dem(source_path: str | Path, output_path: str | Path, dst_crs: str,
                  resolution_m: float, bbox_wgs84: list[float] | None = None,
                  expected_source_crs: str = "EPSG:4326") -> dict:
    """Bilinear horizontal reprojection onto a north-up, metric, aligned grid.

    A separate 0/1 validity raster is warped with bilinear resampling and a
    conservative threshold. An invalid source sample is never silently filled.
    Heights stay in the original vertical datum (CopDEM: EGM2008).
    """
    if not math.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and positive.")
    values, valid, meta = read_raster(source_path)
    if meta["epsg"] != 4326 or expected_source_crs.upper() != "EPSG:4326":
        raise ValueError("This source adapter expects EPSG:4326 DEMs; extend it explicitly for other products.")
    source_bounds = meta["bounds"]
    if bbox_wgs84 is not None:
        if (bbox_wgs84[0] < source_bounds[0] - 1e-8 or bbox_wgs84[1] < source_bounds[1] - 1e-8
                or bbox_wgs84[2] > source_bounds[2] + 1e-8 or bbox_wgs84[3] > source_bounds[3] + 1e-8):
            raise ValueError("Requested bbox must lie inside its source tile.")
    gt, width, height = _target_grid(bbox_wgs84 or source_bounds, dst_crs, resolution_m)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_height = np.where(valid, values, NODATA).astype(np.float32)
    source_mask = valid.astype(np.float32)
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.transform import Affine
        from rasterio.warp import reproject, Resampling
        projected = np.full((height, width), NODATA, dtype=np.float32)
        coverage = np.zeros_like(projected)
        common = dict(src_transform=Affine.from_gdal(*meta["geotransform"]), src_crs=meta["crs"],
                      dst_transform=Affine.from_gdal(*gt), dst_crs=dst_crs, resampling=Resampling.bilinear)
        reproject(source_height, projected, src_nodata=NODATA, dst_nodata=NODATA, **common)
        reproject(source_mask, coverage, src_nodata=None, dst_nodata=0.0, **common)
        projected[(coverage < 1.0 - 1e-6) | ~np.isfinite(projected)] = NODATA
        with rasterio.open(output_path, "w", driver="GTiff", width=width, height=height, count=1,
                           dtype="float32", crs=dst_crs, transform=Affine.from_gdal(*gt),
                           nodata=NODATA, compress="deflate", predictor=3, tiled=True) as dest:
            dest.write(projected, 1)
            dest.set_band_unit(1, "m")
    else:
        from osgeo import gdal, osr
        gdal.UseExceptions()
        osr.UseExceptions()
        srs, target_srs = osr.SpatialReference(), osr.SpatialReference()
        srs.SetFromUserInput(meta["crs"])
        target_srs.SetFromUserInput(dst_crs)
        def memory_raster(array, transform, projection, nodata=None):
            ds = gdal.GetDriverByName("MEM").Create("", array.shape[1], array.shape[0], 1, gdal.GDT_Float32)
            ds.SetGeoTransform(transform)
            ds.SetProjection(projection)
            ds.GetRasterBand(1).WriteArray(array)
            if nodata is not None:
                ds.GetRasterBand(1).SetNoDataValue(float(nodata))
            return ds
        src_h = memory_raster(source_height, meta["geotransform"], srs.ExportToWkt(), NODATA)
        src_m = memory_raster(source_mask, meta["geotransform"], srs.ExportToWkt())
        common = dict(format="MEM", dstSRS=dst_crs, outputBounds=_bounds(gt, width, height),
                      width=width, height=height, resampleAlg="bilinear", outputType=gdal.GDT_Float32)
        dst_h = gdal.Warp("", src_h, srcNodata=NODATA, dstNodata=NODATA, **common)
        dst_m = gdal.Warp("", src_m, dstNodata=0.0, **common)
        projected, coverage = dst_h.ReadAsArray(), dst_m.ReadAsArray()
        projected[(coverage < 1.0 - 1e-6) | ~np.isfinite(projected)] = NODATA
        dst_h.GetRasterBand(1).WriteArray(projected)
        dst_h.GetRasterBand(1).SetUnitType("m")
        dest = gdal.GetDriverByName("GTiff").CreateCopy(str(output_path), dst_h,
                    options=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"])
        dest.FlushCache()
        dest = src_h = src_m = dst_h = dst_m = None
    return {"source_bounds_wgs84": source_bounds, "crop_bounds_wgs84": bbox_wgs84 or source_bounds,
            "crs": dst_crs, "geotransform": list(gt), "bounds": _bounds(gt, width, height),
            "width": width, "height": height, "resolution_m": resolution_m, "backend": backend_name()}


def slope_degrees(height_m: np.ndarray, valid_mask: np.ndarray, resolution_m: float) -> np.ndarray:
    """Central-difference slope in degrees; undefined border/neighbours remain NaN."""
    if height_m.ndim != 2 or valid_mask.shape != height_m.shape:
        raise ValueError("Expected matching 2D height and mask arrays.")
    if not math.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and positive.")
    slope = np.full(height_m.shape, np.nan, dtype=np.float32)
    if min(height_m.shape) < 3:
        return slope
    valid = valid_mask.astype(bool) & np.isfinite(height_m)
    support = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
               & valid[1:-1, :-2] & valid[1:-1, 2:])
    dx = (height_m[1:-1, 2:].astype(np.float64) - height_m[1:-1, :-2]) / (2 * resolution_m)
    dy = (height_m[2:, 1:-1].astype(np.float64) - height_m[:-2, 1:-1]) / (2 * resolution_m)
    inner = np.degrees(np.arctan(np.hypot(dx, dy))).astype(np.float32)
    slope[1:-1, 1:-1] = np.where(support, inner, np.nan)
    return slope


def iter_patch_windows(shape: tuple[int, int], patch_size: int, stride: int) -> Iterator[tuple[int, int]]:
    """Yield full north-up windows only; incomplete right/bottom strips are omitted."""
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive integers.")
    for row in range(0, shape[0] - patch_size + 1, stride):
        for col in range(0, shape[1] - patch_size + 1, stride):
            yield row, col


def patch_geotransform(gt: list[float], row: int, col: int) -> list[float]:
    return [gt[0] + col * gt[1] + row * gt[2], gt[1], gt[2],
            gt[3] + col * gt[4] + row * gt[5], gt[4], gt[5]]


def raster_bounds(gt: list[float], width: int, height: int) -> list[float]:
    return _bounds(gt, width, height)
