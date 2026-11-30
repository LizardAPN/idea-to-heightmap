"""Offline local-DTM checks with small synthetic rasters, never real user data."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from heightmap_data.dataset import HeightmapDataset
from heightmap_data.geo import backend_name
from heightmap_data.local import inspect_local_sources, prepare_local_dataset


def write_local(path, values, x=500000, y=7000000, resolution=2, epsg=25833,
                unit="m", bands=1, dtype="float32", metadata=None):
    """Write a projected fixture through either supported backend."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=dtype)
    gt = (x, resolution, 0, y, 0, -resolution)
    if backend_name() == "rasterio":
        import rasterio
        from rasterio.transform import Affine
        with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1],
                           count=bands, dtype=dtype, crs=f"EPSG:{epsg}" if epsg else None,
                           transform=Affine.from_gdal(*gt), nodata=-9999 if dtype == "float32" else None) as raster:
            for band in range(1, bands + 1):
                raster.write(values, band)
                raster.set_band_unit(band, unit)
            if metadata:
                raster.update_tags(**metadata)
    else:
        from osgeo import gdal, osr
        gdal.UseExceptions()
        raster = gdal.GetDriverByName("GTiff").Create(str(path), values.shape[1], values.shape[0], bands,
                                                    gdal.GDT_Float32 if dtype == "float32" else gdal.GDT_Byte)
        if epsg:
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(epsg)
            raster.SetProjection(crs.ExportToWkt())
        raster.SetGeoTransform(gt)
        for i in range(1, bands + 1):
            band = raster.GetRasterBand(i)
            if dtype == "float32":
                band.SetNoDataValue(-9999)
            band.SetUnitType(unit)
            band.WriteArray(values)
        if metadata:
            raster.SetMetadata(metadata)
        raster.FlushCache()
        raster = None


class LocalPreparationTests(unittest.TestCase):
    def setUp(self):
        try:
            backend_name()
        except ImportError:
            self.skipTest("Install the declared Rasterio extra or use Python with GDAL bindings")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = {
            "schema_version": 1, "dataset_id": "local_fixture", "source_type": "local_geotiff",
            "data_kind": "DTM", "target_crs": "EPSG:25833", "vertical_datum": "NN2000", "height_units": "m",
            "license": {"name": "synthetic fixture", "source_url": "local fixture", "attribution": "test"},
            "paths": {"raw": "data/raw/kartverket", "processed": "data/processed/local", "reports": "reports/local"},
            "resolution_m": 4.0, "patch_size": 32, "stride": 32, "resampling": "average",
            "min_valid_fraction": 1.0, "min_land_fraction": 0.0, "max_land_fraction": 1.0,
            "min_relief_m": 0.0, "land_threshold_m": 1.0, "split_buffer_m": 1024.0,
            "limits": {"max_files": 32, "max_source_pixels": 100000, "max_projected_pixels": 100000,
                       "max_region_pixels": 100000, "max_patches": None},
        }
        self.output = self.root / self.config["paths"]["processed"]

    def path(self, split, name="tile.tif", region=None):
        return self.root / self.config["paths"]["raw"] / split / (region or "region_" + split) / name

    def fixtures(self, columns=64, tiled=False):
        yy, xx = np.mgrid[:64, :columns]
        heights = (100 + (xx + 0.5) + 0.5 * (yy + 0.5)).astype(np.float32)
        for i, split in enumerate(("train", "val", "test")):
            if tiled:
                for col in range(0, columns, 32):
                    write_local(self.path(split, f"tile_{col}.tif"), heights[:, col:col + 32] + 10000 * i,
                                x=500000 + 4000 * i + col * 2)
            else:
                write_local(self.path(split), heights + 10000 * i, x=500000 + 4000 * i)

    def records(self):
        return [json.loads(line) for line in (self.output / "manifest.jsonl").read_text().splitlines()]

    def test_adjacent_tiles_form_one_patch_and_normalize_train_only(self):
        self.fixtures(tiled=True)
        sources = inspect_local_sources(self.config, self.root)
        self.assertEqual(len(sources), 6)
        self.assertTrue(all(s["projected"]["width"] == 16 for s in sources))
        summary = prepare_local_dataset(self.config, self.root)
        self.assertEqual(summary["split_counts"], {"train": 1, "val": 1, "test": 1})
        train_record = next(r for r in self.records() if r["split"] == "train")
        self.assertEqual(len(train_record["contributing_source_ids"]), 2)
        sample = HeightmapDataset(self.output)[0]
        yy, xx = np.mgrid[:32, :32]
        expected = 100 + (xx + 0.5) * 2 + (yy + 0.5)
        np.testing.assert_allclose(sample["height_m"][0], expected, atol=1e-5)
        expected_slope = np.degrees(np.arctan(np.hypot(0.5, 0.25)))
        np.testing.assert_allclose(sample["slope_deg"][0, 1:-1, 15:17], expected_slope, atol=1e-5)
        self.assertTrue(sample["valid_mask"].all())
        self.assertAlmostEqual(summary["normalization"]["mean_m"], float(expected.mean()), places=8)
        self.assertAlmostEqual(summary["normalization"]["std_m"], float(expected.std()), places=8)
        self.assertEqual(summary["normalization"]["source_ids"], [train_record["source_id"]])
        self.assertEqual(sample["metadata"]["vertical_datum"], "NN2000")

    def test_zero_negative_heights_and_nodata_remain_distinct(self):
        self.fixtures()
        yy, xx = np.mgrid[:32, :32]
        height = (100 + xx + yy).astype(np.float32)
        height[:, 0], height[:, 1], height[:, 2] = -20, 0, -9999
        write_local(self.path("train"), height, resolution=4)
        self.config["min_valid_fraction"] = 0.95
        prepare_local_dataset(self.config, self.root)
        sample = HeightmapDataset(self.output)[0]
        self.assertTrue((sample["height_m"][0, :, 0] == -20).all())
        self.assertTrue((sample["height_m"][0, :, 1] == 0).all())
        self.assertTrue(sample["valid_mask"][0, :, :2].all())
        self.assertFalse(sample["valid_mask"][0, :, 2].any())
        self.assertTrue(np.isnan(sample["height_m"][0, :, 2]).all())
        self.assertFalse(sample["land_proxy"][0, :, :3].any())
        self.assertTrue(np.isnan(sample["slope_deg"][0, :, 1:4]).all())

    def test_default_full_validity_rejects_partial_patch(self):
        self.fixtures()
        height = np.arange(4096, dtype=np.float32).reshape(64, 64)
        height[8:10, 8:10] = -9999
        write_local(self.path("train"), height)
        with self.assertRaisesRegex(ValueError, "No accepted patches"):
            prepare_local_dataset(self.config, self.root)
        self.assertFalse(self.output.exists())

    def test_relief_filter_rejects_constant_sea_before_duplicate_check(self):
        yy, xx = np.mgrid[:64, :128]
        for i, split in enumerate(("train", "val", "test")):
            heights = (100 + xx + 0.5 * yy + 10000 * i).astype(np.float32)
            heights[:, :64] = 0  # Legitimately identical sea, in distant regions.
            write_local(self.path(split), heights, x=500000 + 4000 * i)
        self.config["min_relief_m"] = 1.0
        summary = prepare_local_dataset(self.config, self.root)
        self.assertEqual(summary["split_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(summary["rejected"]["low_relief"], 3)
        self.assertTrue(all(record["relief_m"] >= 1.0 for record in self.records()))

    def test_missing_data_fails_without_creating_dataset(self):
        with self.assertRaisesRegex(FileNotFoundError, "No local DEM"):
            inspect_local_sources(self.config, self.root)
        write_local(self.path("train"), np.ones((8, 8), np.float32))
        with self.assertRaisesRegex(ValueError, "Missing GeoTIFF files"):
            prepare_local_dataset(self.config, self.root)
        self.assertFalse(self.output.exists())

    def test_wrong_product_units_crs_and_datum_fail_before_preparation(self):
        self.fixtures()
        scenarios = [({"bands": 3, "dtype": "uint8"}, "one numeric elevation"),
                     ({"unit": "ft"}, "vertical band unit"),
                     ({"epsg": None}, "projected horizontal CRS"),
                     ({"epsg": 4326}, "projected horizontal CRS"),
                     ({"metadata": {"VERTICAL_DATUM": "NN1954"}}, "vertical datum")]
        for options, message in scenarios:
            with self.subTest(options=options):
                write_local(self.path("train"), np.ones((64, 64), np.float32), **options)
                with self.assertRaisesRegex(ValueError, message):
                    inspect_local_sources(self.config, self.root)
        self.assertFalse(self.output.exists())

    def test_point_cloud_is_rejected_with_export_guidance(self):
        self.fixtures()
        self.path("train", "points.laz").write_bytes(b"synthetic format marker")
        with self.assertRaisesRegex(ValueError, "not LAZ/LAS"):
            inspect_local_sources(self.config, self.root)

    def test_explicit_nn2000_realization_cannot_be_hidden_by_generic_declaration(self):
        self.fixtures()
        write_local(self.path("train"), np.arange(4096).reshape(64, 64), metadata={"VERTICAL_DATUM": "NN2000:2025"})
        with self.assertRaisesRegex(ValueError, "realization"):
            inspect_local_sources(self.config, self.root)
        self.config["vertical_datum"] = "NN2000:2025"
        sources = inspect_local_sources(self.config, self.root)
        training = next(source for source in sources if source["split"] == "train")
        self.assertEqual(training["vertical_datum_status"], "metadata_match")

    def test_utm32_metadata_reprojects_to_common_utm33_grid(self):
        self.fixtures()
        write_local(self.path("train"), np.arange(4096).reshape(64, 64), epsg=25832)
        sources = inspect_local_sources(self.config, self.root)
        train = next(s for s in sources if s["split"] == "train")
        self.assertLess(train["projected"]["bounds"][0], 500000)
        self.assertTrue(all(v % 4 == 0 for v in train["projected"]["bounds"]))
        self.assertEqual(train["vertical_datum_status"], "declared_by_user_not_verified_in_file")

    def test_utm32_mosaic_matches_one_file_after_reprojection(self):
        self.fixtures()
        yy, xx = np.mgrid[:256, :256]
        heights = (200 + xx + 0.5 * yy + 10 * np.sin(xx / 20)).astype(np.float32)
        write_local(self.path("train"), heights, epsg=25832)
        summary = prepare_local_dataset(self.config, self.root)
        whole = [HeightmapDataset(self.output)[i]["height_m"] for i in range(summary["split_counts"]["train"])]
        other = self.root / "tiled_inputs"
        raw = self.config["paths"]["raw"]
        for split in ("val", "test"):
            shutil.copytree(self.root / raw / split, other / raw / split)
        for col in (0, 128):
            path = other / raw / "train" / "region_train" / f"tile_{col}.tif"
            write_local(path, heights[:, col:col + 128], x=500000 + col * 2, epsg=25832)
        tiled_summary = prepare_local_dataset(self.config, other)
        dataset = HeightmapDataset(other / self.config["paths"]["processed"])
        self.assertGreater(len(whole), 0)
        self.assertEqual(tiled_summary["split_counts"]["train"], len(whole))
        for i, expected in enumerate(whole):
            np.testing.assert_array_equal(dataset[i]["height_m"], expected)

    def test_adjacent_geographic_splits_and_duplicate_bytes_fail(self):
        self.fixtures()
        values = np.arange(4096).reshape(64, 64)
        write_local(self.path("val"), values, x=500128)
        with self.assertRaisesRegex(ValueError, "Geographic split leakage"):
            inspect_local_sources(self.config, self.root)
        self.path("val").write_bytes(self.path("train").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate GeoTIFF bytes"):
            inspect_local_sources(self.config, self.root)

    def test_pixel_limits_fail_before_raster_projection(self):
        self.fixtures()
        for key in ("max_source_pixels", "max_projected_pixels", "max_region_pixels"):
            config = copy.deepcopy(self.config)
            config["limits"][key] = 10
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "limit|exceeds"):
                prepare_local_dataset(config, self.root)
        self.assertFalse(self.output.exists())

    def test_cache_rechecks_raw_and_prepared_bytes_and_force_keeps_backup(self):
        self.fixtures()
        prepare_local_dataset(self.config, self.root)
        self.assertTrue(prepare_local_dataset(self.config, self.root)["reused"])
        with (self.output / self.records()[0]["path"]).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "output missing/changed"):
            prepare_local_dataset(self.config, self.root)
        prepare_local_dataset(self.config, self.root, force=True)
        self.assertEqual(len(list(self.output.parent.glob("local.backup-*"))), 1)
        write_local(self.path("train"), np.arange(4096).reshape(64, 64))
        with self.assertRaisesRegex(FileExistsError, "inputs/configuration changed"):
            prepare_local_dataset(self.config, self.root)

    def test_smoke_cap_is_explicit_and_balanced(self):
        self.fixtures(columns=128)
        self.config["limits"]["max_patches"] = 3
        summary = prepare_local_dataset(self.config, self.root)
        self.assertEqual(summary["split_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertTrue(summary["truncated_by_explicit_cap"])
        self.assertEqual(summary["rejected"]["not_visited_due_to_explicit_smoke_cap"], 3)


if __name__ == "__main__":
    unittest.main()
