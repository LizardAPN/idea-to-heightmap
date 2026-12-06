"""Paired validation estimates with a terrain, rather than a view, as the sampling unit."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import sha256_file
from .island_water import WATER_TOPOLOGY_METRICS

METRICS = ("rmse_m", "visible_rmse_m", "hidden_rmse_m", "gradient_mae", "normal_error_deg",
           "shoreline_f1", "shoreline_mean_distance_m", *WATER_TOPOLOGY_METRICS)
DELTA_METRICS = tuple(m for m in METRICS if m not in ("land_fraction_pred", "land_fraction_target"))
CONTRASTS = {
    "mixed_minus_tokens08": {"mixed": 1, "tokens08": -1},
    "mixed_minus_legacy08": {"mixed": 1, "legacy08": -1},
    "styled_minus_mixed": {"styled": 1, "mixed": -1},
    "fusion_minus_styled": {"fusion": 1, "styled": -1},
    "water_minus_styled": {"water": 1, "styled": -1},
    "joint_minus_styled": {"joint": 1, "styled": -1},
    "joint_minus_fusion": {"joint": 1, "fusion": -1},
    "joint_minus_water": {"joint": 1, "water": -1},
    "joint_minus_tokens08": {"joint": 1, "tokens08": -1},
    "fusion_water_interaction": {"joint": 1, "fusion": -1, "water": -1, "styled": 1},
}


def _samples(report):
    path = Path(report["output_dir"]) / "per_sample.csv"
    if sha256_file(path) != report["files"]["per_sample.csv"]:
        raise ValueError("Validation per_sample.csv checksum mismatch")
    samples = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sid = row["sample_id"]
            if not sid or not row["terrain_id"] or sid in samples:
                raise ValueError("Invalid or repeated sample/terrain identity in validation table")
            for key in METRICS:
                raw = row.get(key)
                number = None if raw in (None, "", "None") else float(raw)
                if number is not None and not np.isfinite(number):
                    raise ValueError(f"Nonfinite validation metric {key}")
                row[key] = number
            area = row["land_fraction_target"]
            if area is not None:
                row["land_fraction_band"] = "below_33pct" if area < .33 else ("33_to_44pct" if area < .44 else "at_least_44pct")
            samples[sid] = row
    expected = report["request"]["benchmark_request"]["sample_ids"]
    if not samples or list(samples) != expected:
        raise ValueError("Validation rows do not match their frozen benchmark")
    return samples


def _terrain_values(values):
    groups = defaultdict(list)
    n = 0
    for name, value in values:
        if value is not None:
            groups[name].append(value)
            n += 1
    return np.asarray([np.mean(groups[name]) for name in sorted(groups)], dtype=float), n


def _describe(rows, keys):
    description = {"sample_count": len(rows), "terrain_count": len({r["terrain_id"] for r in rows}), "coverage": {}}
    for key in keys:
        values, n = _terrain_values((row["terrain_id"], row[key]) for row in rows)
        description[key] = float(values.mean()) if values.size else None
        description["coverage"][key] = {"samples": n, "terrains": int(values.size)}
    return description


def _estimate(values, seed, repeats):
    terrain, samples = _terrain_values(values)
    ci = None
    if terrain.size >= 2:
        rng = np.random.default_rng(seed)
        draws = rng.choice(terrain, size=(repeats, terrain.size), replace=True)
        ci = np.quantile(draws.mean(axis=1), [.025, .975]).tolist()
    return {"delta": float(terrain.mean()) if terrain.size else None, "ci95": ci,
            "terrain_count": int(terrain.size), "sample_count": samples}


def _camera(rows, seed, repeats):
    pairs = defaultdict(dict)
    for row in rows:
        if not row.get("distance_role"):
            continue
        key = (row["terrain_id"], row.get("camera_pair_id"), row["style_id"])
        role = row["distance_role"]
        if not key[1] or not row.get("height_sha256") or role not in {"near", "far"} or role in pairs[key]:
            raise ValueError("Invalid near/far validation identity")
        pairs[key][role] = row
    differences = []
    incomplete = unknown = 0
    for (terrain, _, _), pair in pairs.items():
        if len(pair) < 2:
            incomplete += 1
            continue
        near, far = pair["near"], pair["far"]
        if near["height_sha256"] != far["height_sha256"] or near["land_fraction_target"] != far["land_fraction_target"]:
            raise ValueError("Near and far views have different ground truth")
        if near["land_fraction_pred"] is None or far["land_fraction_pred"] is None:
            unknown += 1
            continue
        differences.append((terrain, far["land_fraction_pred"] - near["land_fraction_pred"]))
    signed = _estimate(differences, seed, repeats)
    absolute = _estimate(((t, abs(d)) for t, d in differences), seed, repeats)
    return {"pair_count": len(differences), "terrain_count": signed["terrain_count"], "incomplete_pairs": incomplete,
            "undefined_pairs": unknown, "far_minus_near": signed["delta"], "far_minus_near_ci95": signed["ci95"],
            "mean_absolute_drift": absolute["delta"], "mean_absolute_drift_ci95": absolute["ci95"]}


def _effects(tables, weights, seed, repeats):
    reference = tables[next(iter(weights))]
    values = {metric: [] for metric in DELTA_METRICS}
    for sid, first in reference.items():
        rows = [tables[name][sid] for name in weights]
        if any(row["terrain_id"] != first["terrain_id"] or row.get("height_sha256") != first.get("height_sha256") for row in rows):
            raise ValueError("Paired candidates have different validation terrain")
        for metric in DELTA_METRICS:
            if all(row[metric] is not None for row in rows):
                difference = sum(weight * row[metric] for weight, row in zip(weights.values(), rows))
                values[metric].append((first["terrain_id"], difference))
    return [{"metric": name, **_estimate(observations, seed, repeats)} for name, observations in values.items()]


def summarize_generalization(reports, *, seed=42, bootstrap_replicates=2000):
    """Summarize verified geometry benchmark reports indexed by suite and candidate.

    Undefined metrics are omitted pairwise and counts are returned. Intervals
    describe variation over held-out islands for these particular trained models.
    """
    if (type(bootstrap_replicates) is not int or bootstrap_replicates < 1 or type(seed) is not int or seed < 0):
        raise ValueError("Expected positive bootstrap_replicates and a nonnegative integer seed")
    summary = {"protocol": "island_generalization_v1", "bootstrap_seed": seed, "bootstrap_replicates": bootstrap_replicates,
               "rows": [], "paired": [], "camera_pairs": [], "breakdown": []}
    for suite, candidates in reports.items():
        tables = {}
        signature = None
        for model, report in candidates.items():
            request = report["request"]
            if report["split"] != "val" or report["status"] != "complete":
                raise ValueError("Only complete frozen validation can be compared")
            current = (request["benchmark_id"], request.get("water_topology"), request["seed"])
            if signature is not None and signature != current:
                raise ValueError("Incompatible validation suite or metric protocol")
            signature = current
            samples = _samples(report)
            if tables and samples.keys() != next(iter(tables.values())).keys():
                raise ValueError("Cannot pair incomplete sets of validation inputs")
            tables[model] = samples
            rows = list(samples.values())
            label = {"suite": suite, "candidate": model}
            summary["rows"].append({**label, **_describe(rows, METRICS)})
            summary["camera_pairs"].append({**label, **_camera(rows, seed, bootstrap_replicates)})
            for field in ("style_id", "base_recipe", "distance_role", "land_fraction_band", "family", "layout"):
                groups = defaultdict(list)
                for row in rows:
                    if row.get(field):
                        groups[row[field]].append(row)
                for value, members in sorted(groups.items()):
                    summary["breakdown"].append({**label, "field": field, "value": value,
                        **_describe(members, ("rmse_m", "shoreline_f1", "land_fraction_bias", "lake_recall", "bay_ocean_recall"))})
        for name, weights in CONTRASTS.items():
            if weights.keys() <= tables.keys():
                for effect in _effects(tables, weights, seed, bootstrap_replicates):
                    summary["paired"].append({"suite": suite, "contrast": name, **effect})
    return summary
