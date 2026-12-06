"""Study effects must pair inputs exactly, reporting uncertainty over terrains."""
import csv
from pathlib import Path
import tempfile
import unittest

from heightmap_image.data import sha256_file
from heightmap_image.generalization_analysis import summarize_generalization


class GeneralizationAnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def report(self, name, errors, *, altered_truth=False):
        directory = self.root / name
        directory.mkdir()
        path = directory / "per_sample.csv"
        rows = []
        for i, (terrain, error) in enumerate(zip(("a","a","a","a","b","b"), errors)):
            near = i % 2 == 0
            rows.append(dict(terrain_id=terrain, sample_id=str(i), rmse_m=error, camera_pair_id="0",
                             style_id="screenprint" if i in (2,3) else "natural", distance_role="near" if near else "far",
                             height_sha256="wrong" if altered_truth and i == 1 else terrain,
                             land_fraction_target=.4, land_fraction_pred=.42 if near else .36, lake_recall="" if i < 4 else 0))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return {"output_dir": str(directory), "files": {path.name: sha256_file(path)}, "status": "complete", "split": "val",
                "request": {"benchmark_id": "shared", "water_topology": "v1", "seed": 101,
                            "benchmark_request": {"sample_ids": [row["sample_id"] for row in rows]}}}

    def test_five_way_paired_effects_and_matched_camera_drift(self):
        baseline = [10,10,10,10,20,20]
        tables = {key: self.report(key, [x+delta for x in baseline])
                  for key, delta in (("mixed", 0), ("styled", -1), ("fusion", -3), ("water", -4), ("joint", -7))}
        summary = summarize_generalization({"crossed": tables}, bootstrap_replicates=100)
        self.assertEqual(summary["rows"][0]["rmse_m"], 15.)
        self.assertEqual(summary["rows"][0]["coverage"]["lake_recall"], {"samples": 2, "terrains": 1})
        contrast = next(r for r in summary["paired"] if r["contrast"] == "fusion_water_interaction" and r["metric"] == "rmse_m")
        self.assertEqual(contrast["delta"], -1.)
        self.assertEqual(contrast["ci95"], [-1., -1.])
        self.assertEqual(contrast["terrain_count"], 2)
        self.assertEqual(summary["camera_pairs"][0]["pair_count"], 3)
        self.assertAlmostEqual(summary["camera_pairs"][0]["far_minus_near"], -.06)
        self.assertAlmostEqual(summary["camera_pairs"][0]["mean_absolute_drift"], .06)
        self.assertTrue(any(row['value'] == 'screenprint' for row in summary["breakdown"]))

    def test_mismatched_target_and_csv_corruption_are_rejected(self):
        report = self.report("bad", [1]*6, altered_truth=True)
        with self.assertRaisesRegex(ValueError, "ground truth"):
            summarize_generalization({"crossed": {"mixed": report}})
        (self.root / "bad/per_sample.csv").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            summarize_generalization({"crossed": {"mixed": report}})
