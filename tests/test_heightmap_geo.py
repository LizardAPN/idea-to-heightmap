"""Geospatial correctness checks using tiny local rasters, never network data."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from heightmap_data.geo import backend_name, iter_patch_windows, read_raster, slope_degrees
from heightmap_data.prepare import prepare_dataset


def write_dem(path, values, longitude=13.0, latitude=68.04, nodata=-9999.0):
    """Create the same single-band float32 fixture through either supported backend."""
    values = np.asarray(values, dtype=np.float32)
    gt = (longitude, 1 / 3600, 0.0, latitude, 0.0, -1 / 3600)
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.transform import Affine
        with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1],
                           count=1, dtype="float32", crs="EPSG:4326", transform=Affine.from_gdal(*gt),
                           nodata=nodata) as raster:
            raster.write(values, 1)
            raster.set_band_unit(1, "m")
    else:
        from osgeo import gdal, osr
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(4326)
        raster = gdal.GetDriverByName("GTiff").Create(str(path), values.shape[1], values.shape[0], 1, gdal.GDT_Float32)
        raster.SetProjection(crs.ExportToWkt())
        raster.SetGeoTransform(gt)
        band = raster.GetRasterBand(1)
        band.SetNoDataValue(nodata)
        band.SetUnitType("m")
        band.WriteArray(values)
        raster.FlushCache()
        raster = None


class GeometryMathTests(unittest.TestCase):
    def test_slope_uses_real_horizontal_spacing(self):
        heights = np.tile(np.arange(7, dtype=np.float32) * 30, (7, 1))
        valid = np.ones_like(heights, dtype=bool)
        slope = slope_degrees(heights, valid, 30)
        np.testing.assert_allclose(slope[1:-1, 1:-1], 45.0, atol=1e-5)
        coarser = slope_degrees(heights, valid, 60)
        np.testing.assert_allclose(coarser[1:-1, 1:-1], np.degrees(np.arctan(0.5)), atol=1e-5)
        self.assertTrue(np.isnan(slope[0]).all())
        self.assertTrue(np.isnan(slope[:, -1]).all())

    def test_nodata_does_not_create_spurious_cliffs(self):
        heights = np.zeros((7, 7), dtype=np.float32)
        heights[3, 3] = np.nan
        valid = np.isfinite(heights)
        slope = slope_degrees(heights, valid, 30)
        self.assertTrue(np.isnan(slope[3, 3]))
        for row, col in ((2, 3), (4, 3), (3, 2), (3, 4)):
            self.assertTrue(np.isnan(slope[row, col]))
        self.assertEqual(float(slope[1, 1]), 0.0)

    def test_incomplete_edge_windows_are_omitted_without_padding(self):
        self.assertEqual(list(iter_patch_windows((9, 10), 4, 4)), [(0, 0), (0, 4), (4, 0), (4, 4)])


class RasterPreparationTests(unittest.TestCase):
    def setUp(self):
        try:
            backend_name()
        except ImportError:
            self.skipTest("Install the declared Rasterio extra or use Python with GDAL bindings")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.raw = self.root / "data/raw"
        self.raw.mkdir(parents=True)
        yy, xx = np.mgrid[:128, :128]
        self.values = (100 + 0.3 * xx + 0.2 * yy + 20 * np.sin(xx / 4)).astype(np.float32)

    def settings(self, sources):
        return {
            "schema_version": 1, "dataset_id": "local_fixture", "source_crs": "EPSG:4326",
            "vertical_datum": "synthetic_fixture", "resolution_m": 30.0,
            "patch_size": 16, "stride": 16, "min_valid_fraction": 1.0,
            "min_land_fraction": 0.0, "max_land_fraction": 1.0,
            "land_threshold_m": 1.0, "min_relief_m": 0.0, "max_download_mb": 4,
            "paths": {"raw": "data/raw", "processed": "data/processed", "reports": "reports"},
            "sources": sources,
        }

    def tile(self, name, split, longitude, height_offset=0.0, region=None):
        path = self.raw / (name + ".tif")
        write_dem(path, self.values + height_offset, longitude=longitude)
        return {
            "id": name, "filename": path.name, "region": region or name,
            "split": split, "crs": "EPSG:32633", "sha256": None,
            "url": "https://public.example.org/" + path.name,
            "expected_bytes": path.stat().st_size,
        }

    def test_zero_elevation_is_valid_and_nodata_stays_missing(self):
        path = self.raw / "sea_and_missing.tif"
        heights = np.zeros((5, 5), dtype=np.float32)
        heights[2, 2] = -9999.0
        write_dem(path, heights)
        values, valid, metadata = read_raster(path)
        self.assertEqual(int(valid.sum()), 24)
        self.assertTrue(valid[0, 0])
        self.assertEqual(float(values[0, 0]), 0.0)
        self.assertFalse(valid[2, 2])
        self.assertTrue(np.isnan(values[2, 2]))
        self.assertEqual(metadata["epsg"], 4326)

    def test_normalization_fits_only_accepted_training_pixels(self):
        training = self.tile("training", "train", 13)
        validation = self.tile("validation", "val", 14, height_offset=10_000.0)
        summary = prepare_dataset(self.settings([training, validation]), self.root)
        self.assertGreater(summary["split_counts"]["train"], 0)
        self.assertGreater(summary["split_counts"]["val"], 0)
        processed = self.root / "data/processed"
        records = [json.loads(row) for row in (processed / "manifest.jsonl").read_text().splitlines()]
        train_pixels = []
        for record in records:
            if record["split"] == "train":
                with np.load(processed / record["path"]) as patch:
                    self.assertEqual(patch["height_m"].shape, (1, 16, 16))
                    train_pixels.append(patch["height_m"][patch["valid_mask"]].astype(np.float64))
        pixels = np.concatenate(train_pixels)
        normalizer = json.loads((processed / "normalization.json").read_text())
        self.assertAlmostEqual(normalizer["mean_m"], float(pixels.mean()), places=8)
        self.assertAlmostEqual(normalizer["std_m"], float(pixels.std()), places=8)
        self.assertEqual(normalizer["pixel_count"], len(pixels))
        self.assertEqual(normalizer["source_ids"], ["training"])
        self.assertLess(normalizer["mean_m"], 500.0)

    def test_geographic_overlap_across_splits_is_rejected(self):
        training = self.tile("training", "train", 13)
        validation = self.tile("validation", "val", 13, height_offset=500.0)
        with self.assertRaisesRegex(ValueError, "Geographic overlap"):
            prepare_dataset(self.settings([training, validation]), self.root)
        self.assertFalse((self.root / "data/processed").exists())

    def test_duplicate_source_bytes_cannot_hide_in_another_split(self):
        training = self.tile("training", "train", 13)
        validation = self.tile("validation", "val", 14)
        (self.raw / validation["filename"]).write_bytes((self.raw / training["filename"]).read_bytes())
        with self.assertRaisesRegex(ValueError, "Identical source bytes"):
            prepare_dataset(self.settings([training, validation]), self.root)

    def test_cached_preparation_is_reused_but_modified_patch_is_rejected(self):
        settings = self.settings([self.tile("training", "train", 13)])
        first = prepare_dataset(settings, self.root)
        second = prepare_dataset(settings, self.root)
        self.assertTrue(second["reused"])
        self.assertEqual(first["total_patches"], second["total_patches"])
        processed = self.root / "data/processed"
        first_record = json.loads((processed / "manifest.jsonl").read_text().splitlines()[0])
        target = processed / first_record["path"]
        with target.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            prepare_dataset(settings, self.root)


if __name__ == "__main__":
    unittest.main()
