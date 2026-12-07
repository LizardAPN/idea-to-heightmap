"""Keep pose-aligned drift, false-lake counts and island bootstrap units explicit."""
import csv
from pathlib import Path
import tempfile
import unittest

from heightmap_image.data import sha256_file
from heightmap_image.paired_evaluation import summarize_paired_views


class PairedViewEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def report(self, name, *, wrong_target=False, duplicate_far=False, challenge="screenprint"):
        rows = []
        for island in ("lake", "dry", "dry2"):
            for pose in ("0", "1"):
                for style in ("natural", challenge):
                    for distance in ("near", "far"):
                        far = distance == "far"
                        changed = name == "paired" and style == challenge and far
                        lakes = int(island == "lake")
                        rows.append(dict(sample_id=f"{island}_{pose}_{style}_{distance}", terrain_id=island,
                            camera_pair_id=pose, distance_role="near" if (duplicate_far and far) else distance,
                            height_sha256=f"{island}_{pose}" + ("wrong" if wrong_target and far else ""),
                            view_id=f"{pose}{int(far)}", style_id=style, topology_status="measured",
                            land_fraction_pred=.4 - (.03 if changed else .09) * far,
                            land_fraction_target=.4, shoreline_f1=.3 if changed else .2, rmse_m=10,
                            lake_recall=1. if lakes else None, lake_target_count=lakes, lake_matched_count=lakes,
                            lake_pred_count=lakes + int(island == "dry" and not changed)))
        directory = self.root / name
        directory.mkdir()
        path = directory / "per_sample.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return {"output_dir": str(directory), "files": {path.name: sha256_file(path)}, "status": "complete", "split": "val",
                "request": {"benchmark_id": "shared", "water_topology": "v1",
                            "benchmark_request": {"sample_ids": [r["sample_id"] for r in rows]}}}

    def test_rotated_poses_pair_and_terrain_is_the_sampling_unit(self):
        tables = {name: self.report(name) for name in ("joint09", "control", "paired")}
        result = summarize_paired_views(tables, profile="pilot", replicates=100)
        candidate = result["models"]["paired"]
        self.assertEqual((candidate["view_count"], candidate["challenge_pair_count"]), (24, 6))
        self.assertEqual(candidate["false_lake_count"], 6)
        self.assertAlmostEqual(candidate["challenge_drift_pp"], -3.)
        self.assertAlmostEqual(candidate["distance_style_interaction_pp"], 6.)
        contrast = result["paired_minus"]["control"]
        self.assertAlmostEqual(contrast["challenge_far_f1"]["ci95"][0], .1)
        self.assertEqual(contrast["challenge_far_f1"]["terrain_count"], 3)
        self.assertEqual(contrast["lake_recall"]["terrain_count"], 1)
        self.assertEqual(result["decision"], "review_paired")

    def test_matching_sample_ids_do_not_excuse_changed_geometry(self):
        tables = {name: self.report(name, wrong_target=True) for name in ("joint09", "control", "paired")}
        with self.assertRaisesRegex(ValueError, "targets differ"):
            summarize_paired_views(tables, profile="pilot")

    def test_smoke_never_recommends_weights(self):
        tables = {name: self.report(name, challenge="toon") for name in ("joint09", "control", "paired")}
        result = summarize_paired_views(tables, profile="smoke", replicates=10)
        self.assertEqual(result["decision"], "smoke_only")
        self.assertFalse(result["held_out_render_style"])
