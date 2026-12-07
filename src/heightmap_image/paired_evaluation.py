"""Stage 10 validation on the exact stage 09 islands, with terrain-level uncertainty."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .generalization_analysis import _describe, _estimate, _samples
from .geometry_detail_study import _identifier, _write

CANDIDATES = ("joint09", "control", "paired")
IDENTITY = ("terrain_id", "height_sha256", "view_id", "camera_pair_id", "distance_role",
            "style_id", "land_fraction_target", "lake_target_count")
METRICS = ("challenge_far_f1", "challenge_far_rmse_m", "challenge_drift_pp",
           "challenge_absolute_drift_pp", "distance_style_interaction_pp", "natural_f1", "natural_rmse_m",
           "false_lakes_per_view", "lake_recall", "overall_rmse_m")


def _island_metrics(rows, challenge_style):
    """Within each island, average RGB-level measures before sampling islands."""
    rows = list(rows)
    by_style_role = defaultdict(list)
    cameras = defaultdict(dict)
    false_count = 0
    lake_recall = []
    for row in rows:
        if (row["topology_status"] != "measured" or
                any(row[key] is None for key in ("shoreline_f1", "rmse_m", "land_fraction_pred"))):
            raise ValueError("Incomplete water or shore measurement on crossed validation")
        role, style, pair_id = row["distance_role"], row["style_id"], row["camera_pair_id"]
        if role not in ("near", "far") or not pair_id:
            raise ValueError("Missing near/far camera identity")
        pair = cameras[pair_id, style]
        if role in pair:
            raise ValueError("Repeated view in a near/far pair")
        pair[role] = row
        by_style_role[style, role].append(row)
        matched, predicted = int(row["lake_matched_count"]), int(row["lake_pred_count"])
        if not 0 <= matched <= min(predicted, int(row["lake_target_count"])):
            raise ValueError("Inconsistent lake components")
        false_count += predicted - matched
        if row["lake_recall"] is not None:
            lake_recall.append(row["lake_recall"])
    # Targets can rotate between different camera-pair IDs on one island.
    # Only styles and distances of the same pose share an oriented target.
    targets = defaultdict(set)
    for row in rows:
        targets[row["camera_pair_id"]].add((row["height_sha256"], row["land_fraction_target"]))
    drift_by_style = defaultdict(list)
    if (any(len(group) != 1 for group in targets.values()) or
            {p for p, s in cameras if s == challenge_style} != {p for p, _ in cameras} or
            {p for p, s in cameras if s == "natural"} != {p for p, _ in cameras}):
        raise ValueError("Styles or targets differ across matched cameras")
    for (_, style), pair in cameras.items():
        if set(pair) != {"near", "far"}:
            raise ValueError("Incomplete near/far pair")
        drift_by_style[style].append(100 * (pair["far"]["land_fraction_pred"] - pair["near"]["land_fraction_pred"]))
    drifts = drift_by_style[challenge_style]
    challenge_far = by_style_role[challenge_style, "far"]
    natural = by_style_role["natural", "near"] + by_style_role["natural", "far"]
    return {
        "challenge_far_f1": np.mean([r["shoreline_f1"] for r in challenge_far]),
        "challenge_far_rmse_m": np.mean([r["rmse_m"] for r in challenge_far]),
        "challenge_drift_pp": np.mean(drifts),
        "challenge_absolute_drift_pp": np.mean(np.abs(drifts)),
        "distance_style_interaction_pp": np.mean(drifts) - np.mean(drift_by_style["natural"]),
        "natural_f1": np.mean([r["shoreline_f1"] for r in natural]),
        "natural_rmse_m": np.mean([r["rmse_m"] for r in natural]),
        "false_lakes_per_view": false_count / len(rows),
        "lake_recall": np.mean(lake_recall) if lake_recall else None,
        "overall_rmse_m": np.mean([r["rmse_m"] for r in rows]),
        "false_lake_count": false_count, "view_count": len(rows), "challenge_pair_count": len(drifts),
    }


def summarize_paired_views(candidates, *, profile, seed=42, replicates=2000):
    """Compare the additional pair penalty both with equal extra training and with its parent."""
    if set(candidates) != set(CANDIDATES) or profile not in ("smoke", "pilot", "full"):
        raise ValueError("Expected joint09, control and paired on one crossed benchmark")
    tables = {}
    for name in CANDIDATES:
        report = candidates[name]
        request = report["request"]
        if (report["status"] != "complete" or report["split"] != "val" or request.get("water_topology") != "v1"
                or request["benchmark_id"] != candidates["joint09"]["request"]["benchmark_id"]):
            raise ValueError("Expected complete matched validation with water topology")
        tables[name] = _samples(report)
    reference = tables["joint09"]
    for table in tables.values():
        if table.keys() != reference.keys() or any(
                tuple(row[key] for key in IDENTITY) != tuple(reference[sid][key] for key in IDENTITY)
                for sid, row in table.items()):
            raise ValueError("Candidate input, truth or camera identity differs")
    style = "toon" if profile == "smoke" else "screenprint"
    values = {}
    models, by_style_distance = {}, []
    for name, table in tables.items():
        groups = defaultdict(list)
        for row in table.values():
            groups[row["terrain_id"]].append(row)
        for style_id in sorted({row["style_id"] for row in table.values()}):
            for role in ("near", "far"):
                members = [row for row in table.values() if row["style_id"] == style_id and row["distance_role"] == role]
                by_style_distance.append({"candidate": name, "style": style_id, "distance": role,
                    **_describe(members, ("rmse_m", "shoreline_f1", "land_fraction_pred"))})
        islands = {k: _island_metrics(items, style) for k, items in sorted(groups.items())}
        values[name] = islands
        summary = {}
        for metric in METRICS:
            valid = [r[metric] for r in islands.values() if r[metric] is not None]
            summary[metric] = float(np.mean(valid)) if valid else None
        for key in ("false_lake_count", "view_count", "challenge_pair_count"):
            summary[key] = sum(r[key] for r in islands.values())
        summary["terrain_count"] = len(islands)
        summary["lake_terrain_count"] = sum(r["lake_recall"] is not None for r in islands.values())
        models[name] = summary

    contrasts = {}
    for baseline in ("control", "joint09"):
        contrasts[baseline] = {}
        for metric in METRICS:
            differences = [(k, row[metric] - values[baseline][k][metric]) for k, row in values["paired"].items()
                           if row[metric] is not None and values[baseline][k][metric] is not None]
            interval = _estimate(differences, seed, replicates)
            contrasts[baseline][metric] = {key: interval[key] for key in ("delta", "ci95", "terrain_count")}

    # A validation recommendation only. Keep the active model until a human reviews the outputs.
    primary_ci = contrasts["control"]["challenge_far_f1"]["ci95"]
    checks = {"far_f1_paired_ci_above_control": primary_ci is not None and primary_ci[0] > 0}
    for name in ("control", "joint09"):
        candidate, base = models["paired"], models[name]
        checks.update({
            "higher_far_f1_than_" + name: candidate["challenge_far_f1"] > base["challenge_far_f1"],
            "smaller_absolute_drift_than_" + name: candidate["challenge_absolute_drift_pp"] < base["challenge_absolute_drift_pp"],
            "natural_f1_at_least_" + name: candidate["natural_f1"] >= base["natural_f1"],
            "natural_rmse_at_most_" + name: candidate["natural_rmse_m"] <= base["natural_rmse_m"],
            "false_lakes_at_most_" + name: candidate["false_lake_count"] <= base["false_lake_count"],
            "lake_recall_at_least_" + name: candidate["lake_recall"] is not None and base["lake_recall"] is not None
                                            and candidate["lake_recall"] >= base["lake_recall"],
        })
    decision = "smoke_only" if profile == "smoke" else ("review_paired" if all(checks.values()) else "keep_joint09")
    return {"challenge_style": style, "held_out_render_style": profile != "smoke", "models": models,
            "by_style_distance": by_style_distance, "paired_minus": contrasts, "checks": checks, "decision": decision, "bootstrap_unit": "terrain_id",
            "bootstrap_seed": seed, "bootstrap_replicates": replicates}


def evaluate_paired_study(plan, *, device="auto", attempt="v1"):
    from .geometry_benchmark import evaluate_geometry_benchmark
    from .paired_study import paired_candidates

    _identifier(attempt, "attempt")
    candidates = paired_candidates(plan)
    output = Path(plan["report_dir"]) / attempt
    overview, crossed = [], {}
    for suite, benchmark in plan["benchmarks"].items():
        for name in CANDIDATES:
            candidate = candidates[name]
            print(f"{suite} / {name}", flush=True)
            report = evaluate_geometry_benchmark(candidate["checkpoint"], benchmark,
                candidate_name=name, training_dataset_dir=candidate["training_dataset_dir"],
                output_dir=output / suite / name, local_dino_repo=plan["local_dino_repo"],
                device=device, water_topology=True, save_predictions=1)
            if report["request"]["checkpoint_sha256"] != candidate["checkpoint_sha256"]:
                raise ValueError(f"Evaluated checkpoint changed: {name}")
            overview.append({"suite": suite, "candidate": name,
                             **_describe(list(_samples(report).values()), ("rmse_m", "shoreline_f1", "lake_recall"))})
            if suite == "crossed":
                crossed[name] = report
    result = {"schema_version": 1, "study_id": plan["study_id"], "status": "complete", "attempt": attempt,
              "summary": summarize_paired_views(crossed, profile=plan["profile"], seed=plan["seed"]),
              "suites": overview, "benchmark_ids": {k: b["benchmark_id"] for k, b in plan["benchmarks"].items()},
              "checkpoint_sha256": {k: c["checkpoint_sha256"] for k, c in candidates.items()},
              "output_dir": str(output), "test_evaluated": False, "active_selection_changed": False}
    _write(output / "evaluation.json", result)
    return result
