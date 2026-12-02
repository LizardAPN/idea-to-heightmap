"""Analytical shoreline fixtures: metric scale, omissions and nodata holes."""
import unittest

import numpy as np

from heightmap_image.coast_metrics import (SHORELINE_METRICS,
                                          aggregate_shoreline_by_terrain,
                                          shoreline_metrics)


class ShorelineMetricTests(unittest.TestCase):
    def test_parallel_straight_coasts_have_known_metric_distance(self):
        target = np.tile(np.arange(-4., 5.), (9, 1))
        result = shoreline_metrics(target - 1, target, np.ones_like(target, bool),
                                   extent_m=8, water_level_m=0, boundary_tolerance_m=.5)
        self.assertEqual(result["shoreline_status"], "measured")
        self.assertAlmostEqual(result["shoreline_mean_distance_m"], 1.)
        self.assertAlmostEqual(result["land_iou"], .8)
        self.assertAlmostEqual(result["water_iou"], .8)
        self.assertEqual(result["shoreline_f1"], 0.)
        wider = shoreline_metrics(target - 1, target, np.ones_like(target, bool),
                                  extent_m=8, water_level_m=0, boundary_tolerance_m=1.)
        self.assertEqual(wider["shoreline_f1"], 1.)

    def test_interpolated_crossing_is_subpixel_and_resolution_consistent(self):
        for size in (9, 17, 65):
            target = np.tile(np.linspace(-4., 4., size), (size, 1))
            result = shoreline_metrics(target - .37, target, np.ones_like(target, bool),
                                       extent_m=8, water_level_m=0, boundary_tolerance_m=.4)
            self.assertAlmostEqual(result["shoreline_mean_distance_m"], .37, places=10)
            self.assertEqual(result["shoreline_f1"], 1.)

    def test_nonzero_water_plane_and_height_offset_are_consistent(self):
        target = np.tile(np.linspace(-4., 4., 9), (9, 1))
        base = shoreline_metrics(target - 1, target, np.ones_like(target, bool), extent_m=8, water_level_m=0)
        offset = shoreline_metrics(target + 99, target + 100, np.ones_like(target, bool),
                                   extent_m=8, water_level_m=100)
        for key in SHORELINE_METRICS:
            self.assertEqual(base[key], offset[key])

    def test_extent_scales_distances_and_tolerance_without_changing_iou(self):
        target = np.tile(np.arange(-4., 5.), (9, 1))
        unit = shoreline_metrics(target - 1, target, np.ones_like(target, bool), extent_m=8,
                                 water_level_m=0, boundary_tolerance_m=.6)
        scaled = shoreline_metrics(target - 1, target, np.ones_like(target, bool), extent_m=80,
                                   water_level_m=0, boundary_tolerance_m=6.)
        self.assertEqual(scaled["land_iou"], unit["land_iou"])
        self.assertAlmostEqual(scaled["shoreline_mean_distance_m"], 10 * unit["shoreline_mean_distance_m"])
        self.assertEqual(scaled["shoreline_f1"], unit["shoreline_f1"])

    def test_nodata_hole_and_map_edges_do_not_create_a_coast(self):
        target = np.ones((9, 9))
        valid = np.ones_like(target, bool)
        valid[3:6, 3:6] = False
        target[~valid] = np.nan
        result = shoreline_metrics(target, target, valid, extent_m=80, water_level_m=0)
        self.assertEqual(result["shoreline_status"], "no_boundary")
        self.assertEqual(result["predicted_boundary_points"], 0)
        self.assertIsNone(result["shoreline_mean_distance_m"])
        self.assertIsNone(result["shoreline_f1"])
        self.assertIsNone(result["water_iou"])
        self.assertEqual(result["land_iou"], 1.)

    def test_nodata_gap_never_bridges_disconnected_land_and_water(self):
        target = np.tile(np.arange(-4., 5.), (9, 1))
        valid = np.ones_like(target, bool)
        valid[:, 3:5] = False
        result = shoreline_metrics(target, target, valid, extent_m=8, water_level_m=0)
        self.assertEqual(result["shoreline_status"], "no_boundary")
        self.assertEqual(result["target_boundary_points"], 0)

    def test_missing_predicted_boundary_is_a_failure_not_zero_distance(self):
        target = np.tile(np.arange(-4., 5.), (9, 1))
        result = shoreline_metrics(np.ones_like(target), target, np.ones_like(target, bool),
                                   extent_m=8, water_level_m=0)
        self.assertEqual(result["shoreline_status"], "missing_predicted_boundary")
        self.assertIsNone(result["shoreline_mean_distance_m"])
        self.assertIsNone(result["shoreline_precision"])
        self.assertEqual(result["shoreline_recall"], 0.)
        self.assertEqual(result["shoreline_f1"], 0.)

    def test_missing_target_boundary_is_explicit(self):
        prediction = np.tile(np.arange(-4., 5.), (9, 1))
        result = shoreline_metrics(prediction, np.ones_like(prediction), np.ones_like(prediction, bool),
                                   extent_m=8, water_level_m=0)
        self.assertEqual(result["shoreline_status"], "missing_target_boundary")
        self.assertIsNone(result["shoreline_mean_distance_m"])
        self.assertEqual(result["shoreline_precision"], 0.)
        self.assertIsNone(result["shoreline_recall"])
        self.assertEqual(result["shoreline_f1"], 0.)

    def test_no_valid_or_unknown_water_are_not_filled_with_scores(self):
        for valid, water, status in [(np.zeros((3, 3), bool), 0., "no_valid_pixels"),
                                     (np.ones((3, 3), bool), None, "unknown_water_level")]:
            result = shoreline_metrics(np.ones((3, 3)), np.ones((3, 3)), valid,
                                       extent_m=8, water_level_m=water)
            self.assertEqual(result["shoreline_status"], status)
            self.assertTrue(all(result[key] is None for key in SHORELINE_METRICS))

    def test_invalid_known_values_are_rejected(self):
        target = np.zeros((3, 3))
        valid = np.ones_like(target, bool)
        for kwargs in ({"extent_m": 0, "water_level_m": 0},
                       {"extent_m": 8, "water_level_m": float("nan")},
                       {"extent_m": 8, "water_level_m": 0, "boundary_tolerance_m": -1}):
            with self.assertRaises(ValueError):
                shoreline_metrics(target, target, valid, **kwargs)
        prediction = target.copy()
        prediction[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            shoreline_metrics(prediction, target, valid, extent_m=8, water_level_m=0)
        with self.assertRaisesRegex(ValueError, "valid_mask"):
            shoreline_metrics(target, target, np.full_like(target, .5), extent_m=8, water_level_m=0)

    def test_macro_aggregation_is_equal_terrain_and_reports_coverage(self):
        rows = [{"terrain_id": "a", "land_iou": .2, "shoreline_f1": .3, "shoreline_status": "measured"}] * 4
        rows += [{"terrain_id": "b", "land_iou": .8, "shoreline_f1": .7, "shoreline_status": "measured"},
                 {"terrain_id": "c", "land_iou": None, "shoreline_f1": None, "shoreline_status": "unknown_water_level"}]
        report = aggregate_shoreline_by_terrain(rows)
        self.assertAlmostEqual(report["land_iou"], .5)
        self.assertAlmostEqual(report["shoreline_f1"], .5)
        self.assertEqual(report["land_iou_terrain_count"], 2)
        self.assertEqual(report["land_iou_sample_count"], 5)
        self.assertEqual(report["terrain_count"], 3)
        self.assertEqual(report["shoreline_status_counts"]["unknown_water_level"], 1)
        self.assertIsNone(report["shoreline_mean_distance_m"])


if __name__ == "__main__":
    unittest.main()
