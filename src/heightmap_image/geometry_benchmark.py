"""Explicit, immutable cross-corpus UNet evaluation in physical world units.

Ordinary evaluation intentionally requires the training corpus fingerprint.
This module is the separate opt-in protocol for a frozen held-out benchmark.
Every candidate uses its own training normalization, the same benchmark RGB
and metre-valued truth, and an endpoint-aligned common target grid. Nothing
here changes the notebook workflow's active model selection.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from scipy.ndimage import map_coordinates

from .data import (
    _geometry_digest, audit_dataset, dataset_fingerprint, load_normalization,
    load_numpy_sample, load_records, sha256_file,
)
from .evaluation import balanced_indices, write_json
from .metrics import aggregate_by_terrain, height_metrics

PROTOCOL = "frozen-geometry-benchmark-v1"
RESAMPLING = "bilinear-node-centred-align-endpoints-v1"
HEIGHT_METRICS = ("mae_m", "rmse_m", "visible_rmse_m", "hidden_rmse_m", "gradient_mae", "normal_error_deg")
SHORE_METRICS = ("land_iou", "water_iou", "shoreline_mean_distance_m", "shoreline_precision",
                 "shoreline_recall", "shoreline_f1")
METRICS = HEIGHT_METRICS + SHORE_METRICS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _name(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) is None:
        raise ValueError("Benchmark/candidate name must contain 1–80 safe ASCII characters")
    return value


def _file(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or Path(relative).is_absolute():
        raise ValueError("Artifact paths must be relative POSIX paths")
    resolved = (Path(root) / relative).resolve()
    if not resolved.is_relative_to(Path(root).resolve()) or resolved == Path(root).resolve():
        raise ValueError("Artifact path escapes its directory")
    return resolved


def _split(split, allow_test):
    if split not in ("val", "test"):
        raise ValueError("A frozen benchmark must use a held-out val or test split")
    if not isinstance(allow_test, bool):
        raise ValueError("allow_test must be boolean")
    if split == "test" and not allow_test:
        raise ValueError("Test evaluation needs explicit allow_test=True after validation selection")


def _tolerance(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("boundary_tolerance_m must be finite and positive")
    return float(value)


def resample_prediction(prediction_m, height_size):
    """Sample a metre-valued node-centred field on the same physical square.

    First/last row and column represent the same world endpoints at every
    resolution. This interpolation adds no inferred terrain detail.
    """
    field = np.asarray(prediction_m, dtype=np.float64)
    if field.ndim != 2 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError("Prediction must be a finite two-dimensional node grid")
    if isinstance(height_size, bool) or not isinstance(height_size, int) or height_size < 2:
        raise ValueError("Common grid size must be an integer >=2")
    if field.shape == (height_size, height_size):
        return field.copy()
    rows, columns = np.meshgrid(np.linspace(0, field.shape[0] - 1, height_size),
                               np.linspace(0, field.shape[1] - 1, height_size), indexing="ij")
    return map_coordinates(field, [rows, columns], order=1, mode="nearest", prefilter=False)


def _resolve_benchmark(benchmark, dataset_dir=None, *, allow_test=False):
    if isinstance(benchmark, (str, Path)):
        path = Path(benchmark).expanduser().resolve()
        if path.is_dir():
            path /= "benchmark.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        output = path.parent
    elif isinstance(benchmark, dict):
        receipt = copy.deepcopy(benchmark)
        output = Path(receipt["output_dir"]).expanduser().resolve()
    else:
        raise TypeError("benchmark must be a receipt mapping or benchmark.json path")
    if receipt.get("schema_version") != 1 or receipt.get("status") != "complete":
        raise ValueError("Incomplete or unsupported frozen benchmark receipt")
    request = receipt.get("request", {})
    if request.get("protocol") != PROTOCOL or receipt.get("benchmark_id") != _digest(request)[:16]:
        raise ValueError("Frozen benchmark request identity is invalid")
    _split(request.get("split"), allow_test)
    _tolerance(request.get("boundary_tolerance_m"))
    if receipt.get("files") != {"samples.jsonl": request.get("samples_sha256")}:
        raise ValueError("Frozen benchmark artifact inventory is invalid")
    samples = _file(output, "samples.jsonl")
    if not samples.is_file() or sha256_file(samples) != request["samples_sha256"]:
        raise ValueError("Frozen benchmark sample manifest checksum mismatch")
    records = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or [row["sample_id"] for row in records] != request["sample_ids"]:
        raise ValueError("Frozen benchmark sample identities differ from the request")
    if len(set(request["sample_ids"])) != len(records):
        raise ValueError("Frozen benchmark contains duplicate sample identities")
    source = Path(dataset_dir or receipt["source_dataset_dir"]).expanduser().resolve()
    audited = audit_dataset(source, verify_files=True)
    if audited["fingerprint"] != request["source_dataset_fingerprint"]:
        raise ValueError("Frozen benchmark source dataset fingerprint changed")
    current = {row["sample_id"]: row for row in load_records(source, request["split"])}
    if any(current.get(row["sample_id"]) != row for row in records):
        raise ValueError("Frozen benchmark records no longer match their held-out source")
    if any(row["height_size"] != request["height_size"] for row in records):
        raise ValueError("Frozen benchmark common target grid is inconsistent")
    result = copy.deepcopy(receipt)
    result.update(output_dir=str(output), source_dataset_dir=str(source))
    return result, records


def verify_geometry_benchmark(benchmark, *, dataset_dir=None, allow_test=False):
    """Read-only validation and optional relocation of a frozen benchmark.

    Returns its receipt with current runtime locators. The source manifest,
    dataset audit, frozen sample hashes and exact record binding are checked;
    neither the source corpus nor the stored receipt is rewritten.
    """
    receipt, _ = _resolve_benchmark(benchmark, dataset_dir, allow_test=allow_test)
    return receipt


def create_geometry_benchmark(dataset_dir, output_dir, *, split="val", max_samples=None,
                              name="geometry_v2", allow_test=False, boundary_tolerance_m=16.0):
    """Freeze one explicit held-out suite before comparing any checkpoints.

    ``dataset_dir`` must be an independently generated and audited paired
    corpus, or the original corpus for a separately named legacy-val suite.
    Only val/test rows are frozen; the source corpus's train rows are never
    benchmark inputs and its normalization never decodes candidate outputs.
    """
    _split(split, allow_test)
    tolerance = _tolerance(boundary_tolerance_m)
    name = _name(name)
    source, output = Path(dataset_dir).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    audited = audit_dataset(source, verify_files=True)
    rows = load_records(source, split)
    chosen = [rows[i] for i in balanced_indices(rows, max_samples)]
    serialized = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in chosen)
    manifest_digest = hashlib.sha256(serialized.encode()).hexdigest()
    request = {"protocol": PROTOCOL, "name": name, "split": split,
               "source_dataset_fingerprint": audited["fingerprint"],
               "source_manifest_sha256": sha256_file(source / "manifest.jsonl"),
               "sample_ids": [row["sample_id"] for row in chosen],
               "samples_sha256": manifest_digest, "height_size": audited["height_size"],
               "boundary_tolerance_m": tolerance, "resampling": RESAMPLING,
               "coordinate_convention": "node-centred; row0_north_camera_bottom; metric square extent"}
    receipt_path = output / "benchmark.json"
    if receipt_path.exists():
        existing, _ = _resolve_benchmark(receipt_path, source, allow_test=allow_test)
        if existing["request"] != request:
            raise FileExistsError("Benchmark directory belongs to another frozen request")
        return existing
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete benchmark directory exists; choose a new output_dir")
    output.mkdir(parents=True, exist_ok=True)
    (output / "samples.jsonl").write_text(serialized, encoding="utf-8")
    receipt = {"schema_version": 1, "status": "complete", "benchmark_id": _digest(request)[:16],
               "request": request, "source_dataset_dir": str(source), "output_dir": str(output),
               "sample_count": len(chosen), "terrain_count": len({row["terrain_id"] for row in chosen}),
               "files": {"samples.jsonl": manifest_digest},
               "note": "Frozen physical ground truth; no training targets or candidate predictions are stored here. "
                       "Test suites require explicit opt-in and cannot rank/select models."}
    write_json(receipt_path, receipt)
    return receipt


def _provenance_signatures(row):
    source = row.get("source") or {}
    kind = str(source.get("kind", "unknown"))
    signatures = set()
    for key in ("geometry_descriptor_sha256", "descriptor_sha256", "geometry_fingerprint",
                "geometry_sha256", "master_geometry_sha256", "source_sha256", "patch_sha256"):
        value = source.get(key)
        if isinstance(value, str) and value:
            signatures.add("source-hash:" + value)
    for key in ("source_id", "patch_id", "region"):
        value = source.get(key)
        if value is not None:
            signatures.add(f"{kind}:{key}:{value}")
    if kind == "procedural" and source.get("seed") is not None:
        identity = {"kind": kind, "recipe": source.get("geometry_recipe", "legacy"),
                    "seed": source["seed"], "family": source.get("family"), "extent_m": row["extent_m"]}
        signatures.add("procedural-parameters:" + _digest(identity))
    return signatures


def _geometry_signatures(root, rows):
    result, visited = set(), set()
    for row in rows:
        identity = (row["height_path"], row["extent_m"])
        if identity in visited:
            continue
        visited.add(identity)
        with np.load(_file(root, row["height_path"]), allow_pickle=False) as arrays:
            result.add(_geometry_digest(arrays["height_m"], np.asarray(arrays["valid_mask"], dtype=bool),
                                        row["extent_m"]))
    return result


def _assert_no_training_overlap(training_dir, train_rows, benchmark_dir, benchmark_rows):
    """Compare benchmark rows with candidate TRAIN, allowing its own held-out val."""
    checks = {}
    for key in ("sample_id", "terrain_id", "group_id", "rgb_sha256", "height_sha256"):
        overlap = {row[key] for row in train_rows} & {row[key] for row in benchmark_rows}
        checks[key] = len(overlap)
    training_sources = set().union(*(_provenance_signatures(row) for row in train_rows))
    benchmark_sources = set().union(*(_provenance_signatures(row) for row in benchmark_rows))
    checks["source_provenance"] = len(training_sources & benchmark_sources)
    checks["exact_rotation_invariant_geometry"] = len(
        _geometry_signatures(training_dir, train_rows) & _geometry_signatures(benchmark_dir, benchmark_rows))
    if any(checks.values()):
        failed = ", ".join(f"{key}={count}" for key, count in checks.items() if count)
        raise ValueError("Frozen benchmark overlaps candidate training data: " + failed)
    return {"passed": True, "overlap_counts": checks,
            "candidate_train_terrain_count": len({row["terrain_id"] for row in train_rows}),
            "benchmark_terrain_count": len({row["terrain_id"] for row in benchmark_rows}),
            "train_provenance_signature_count": len(training_sources),
            "benchmark_provenance_signature_count": len(benchmark_sources),
            "scope": "Candidate train split only; identities, file hashes, available source lineage and exact geometry. "
                     "Unknown external provenance or approximate geometric similarity cannot be established by these checks."}


def _aggregate(rows):
    from .coast_metrics import aggregate_shoreline_by_terrain
    result = {**aggregate_by_terrain(rows), **aggregate_shoreline_by_terrain(rows)}
    result["aggregation"] = ("Equal terrain weight after per-sample means; RMSE is mean sample RMSE, not pooled pixel RMSE. "
                             "Undefined shoreline metrics excluded with explicit coverage/status counts.")
    return result


def _groups(rows, key):
    return {label: _aggregate([row for row in rows if row[key] == label]) for label in sorted({row[key] for row in rows})}


def _camera_band(row):
    camera = row.get("camera") or {}
    if camera.get("view_band"):
        return str(camera["view_band"])
    elevation = camera.get("elevation_deg")
    if elevation is None:
        return "unknown"
    return "low" if elevation < 40 else ("mid" if elevation < 65 else "high")


def _parse_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in METRICS:
            raw = row.get(key)
            row[key] = None if raw in (None, "", "None") else float(raw)
            if row[key] is not None and (not math.isfinite(row[key]) or row[key] < 0):
                raise ValueError(f"Cached geometry metric is invalid: {key}")
        for key in ("valid_pixels", "visible_pixels", "hidden_pixels"):
            if key in row and row[key] not in (None, ""):
                row[key] = int(row[key])
    return rows


def _same_summary(actual, expected, label):
    if set(actual) != set(expected):
        raise ValueError(f"Cached {label} metric keys differ from CSV")
    for key, value in actual.items():
        stored = expected[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not isinstance(stored, (int, float)) or not math.isclose(value, stored, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Cached {label} aggregate differs from CSV: {key}")
        elif value != stored:
            raise ValueError(f"Cached {label} aggregate differs from CSV: {key}")


def verify_geometry_evaluation(report, *, output_dir=None, request=None):
    """Validate a cached metric report without importing Torch or loading weights."""
    result = copy.deepcopy(report)
    output = Path(output_dir or report["output_dir"]).expanduser().resolve()
    if report.get("schema_version") != 1 or report.get("protocol") != PROTOCOL or report.get("status") != "complete":
        raise ValueError("Incomplete or unsupported geometry evaluation")
    if request is not None and report.get("request") != request:
        raise FileExistsError("Geometry evaluation directory belongs to another request")
    bound = report.get("request", {})
    benchmark_request = bound.get("benchmark_request", {})
    if (bound.get("protocol") != PROTOCOL or benchmark_request.get("protocol") != PROTOCOL
            or bound.get("benchmark_id") != _digest(benchmark_request)[:16]
            or report.get("split") != benchmark_request.get("split")
            or report["split"] not in ("val", "test")
            or bound.get("resampling") != RESAMPLING):
        raise ValueError("Geometry evaluation has an invalid benchmark binding")
    expected = {"per_sample.csv"} | {row["prediction_path"] for row in report.get("previews", [])}
    if set(report.get("files", {})) != expected:
        raise ValueError("Geometry evaluation artifact inventory is incomplete")
    for relative, checksum in report["files"].items():
        path = _file(output, relative)
        if not path.is_file() or sha256_file(path) != checksum:
            raise ValueError(f"Cached geometry evaluation checksum mismatch: {relative}")
    rows = _parse_rows(output / "per_sample.csv")
    if [row["sample_id"] for row in rows] != report["request"]["benchmark_request"]["sample_ids"]:
        raise ValueError("Cached geometry evaluation sample identities differ")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Cached geometry evaluation has repeated samples")
    _same_summary(_aggregate(rows), report["metrics"], "geometry")
    for key in ("terrain_id", "style_id", "view_id", "family", "layout", "camera_band"):
        expected_groups = _groups(rows, key)
        stored_groups = report["breakdown"].get(key, {})
        if set(expected_groups) != set(stored_groups):
            raise ValueError(f"Cached {key} coverage differs from CSV")
        for label, values in expected_groups.items():
            _same_summary(values, stored_groups[label], key)
    shape = (report["request"]["benchmark_request"]["height_size"],) * 2
    native = (report["request"]["native_height_size"],) * 2
    lookup = {row["sample_id"]: row for row in rows}
    for preview in report.get("previews", []):
        if preview["sample_id"] not in lookup:
            raise ValueError("Cached preview is outside benchmark sample identities")
        with np.load(_file(output, preview["prediction_path"]), allow_pickle=False) as arrays:
            for key in ("prediction_m", "target_m", "valid_mask", "visible_mask"):
                if arrays[key].shape != shape:
                    raise ValueError("Cached benchmark prediction/target grid mismatch")
            if arrays["native_prediction_m"].shape != native:
                raise ValueError("Cached native prediction grid mismatch")
            prediction = resample_prediction(arrays["native_prediction_m"], shape[0])
            if not np.allclose(prediction, arrays["prediction_m"], rtol=1e-7, atol=1e-6):
                raise ValueError("Cached common grid does not match recorded native prediction")
            actual = height_metrics(arrays["prediction_m"], arrays["target_m"], arrays["valid_mask"],
                                    extent_m=float(arrays["extent_m"]), visible_mask=arrays["visible_mask"])
            from .coast_metrics import shoreline_metrics
            water_level = float(arrays["water_level_m"])
            actual.update(shoreline_metrics(arrays["prediction_m"], arrays["target_m"], arrays["valid_mask"],
                                           extent_m=float(arrays["extent_m"]),
                                           water_level_m=None if math.isnan(water_level) else water_level,
                                           boundary_tolerance_m=benchmark_request["boundary_tolerance_m"]))
            row = lookup[preview["sample_id"]]
            if bound.get("water_topology") == "v1":
                from .island_water import water_topology_metrics
                water = water_topology_metrics(prediction, arrays["target_m"], arrays["valid_mask"],
                    extent_m=float(arrays["extent_m"]), water_level_m=None if math.isnan(water_level) else water_level)
                for key, value in water.items():
                    saved = row[key]
                    if value is None:
                        matches = saved == ""
                    elif isinstance(value, str):
                        matches = saved == value
                    else:
                        matches = math.isclose(float(value), float(saved), abs_tol=1e-7)
                    if not matches:
                        raise ValueError(f"Cached preview water metric differs: {key}")
            for key in METRICS:
                if actual[key] is None:
                    if row[key] is not None:
                        raise ValueError("Cached preview metric eligibility differs from CSV")
                elif row[key] is None or not math.isclose(actual[key], row[key], rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError("Cached preview physical metrics differ from CSV")
    result["output_dir"] = str(output)
    return result


def evaluate_geometry_benchmark(checkpoint_path, benchmark, *, training_dataset_dir=None,
                                dataset_dir=None, output_dir, candidate_name=None, device="auto",
                                allow_test=False, save_predictions=6, seed=101, water_topology=False, local_dino_repo=None):
    """Evaluate one UNet on the immutable common physical benchmark grid.

    Different training corpus fingerprints are accepted only through this
    named protocol, after candidate-training separation and normalization
    checks. ``dataset_dir`` only relocates the unchanged benchmark source.
    """
    from .coast_metrics import shoreline_metrics
    from .inference import load_inference, sample_heightmaps
    if isinstance(save_predictions, bool) or not isinstance(save_predictions, int) or not 0 <= save_predictions <= 128:
        raise ValueError("save_predictions must be an integer in [0,128]")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    frozen, records = _resolve_benchmark(benchmark, dataset_dir, allow_test=allow_test)
    source = Path(frozen["source_dataset_dir"])
    encoder_kwargs = {"local_dino_repo": local_dino_repo} if local_dino_repo is not None else {}
    session = load_inference(checkpoint_path, device, **encoder_kwargs)
    config = session["config"]
    if config["family"] != "unet":
        raise ValueError("This frozen detail study explicitly evaluates UNet only")
    candidate_name = _name(candidate_name or "unet")
    training_root = Path(training_dataset_dir or config["data"]["root"]).expanduser().resolve()
    training_audit = audit_dataset(training_root, verify_files=True)
    if training_audit["fingerprint"] != session["checkpoint"]["data_fingerprint"]:
        raise ValueError("Candidate training dataset fingerprint differs from its checkpoint")
    native_size, image_size = config["data"]["height_size"], config["data"]["image_size"]
    if training_audit["height_size"] != native_size:
        raise ValueError("Candidate training target grid differs from checkpoint native resolution")
    normalization = load_normalization(training_root)
    for key in ("mean_m", "std_m"):
        if float(normalization[key]) != float(session["normalization"][key]):
            raise ValueError("Candidate training normalization differs from checkpoint")
    train_rows = load_records(training_root, "train")
    separation = _assert_no_training_overlap(training_root, train_rows, source, records)
    request = {"protocol": PROTOCOL, "benchmark_id": frozen["benchmark_id"],
               "benchmark_request": frozen["request"], "checkpoint_sha256": session["checkpoint_sha256"],
               "training_dataset_fingerprint": training_audit["fingerprint"],
               "candidate_name": candidate_name, "native_height_size": native_size, "model_image_size": image_size,
               "checkpoint_normalization": {key: float(session["normalization"][key]) for key in ("mean_m", "std_m")},
               "resampling": RESAMPLING, "seed": seed, "save_predictions": save_predictions}
    if water_topology:
        request["water_topology"] = "v1"
    output = Path(output_dir).expanduser().resolve()
    receipt_path = output / "evaluation.json"
    if receipt_path.exists():
        cached = verify_geometry_evaluation(json.loads(receipt_path.read_text(encoding="utf-8")),
                                            output_dir=output, request=request)
        cached.update(checkpoint=str(Path(checkpoint_path).resolve()), training_dataset_dir=str(training_root),
                      benchmark_dir=frozen["output_dir"])
        return cached
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete geometry evaluation exists; choose a new output_dir")
    output.mkdir(parents=True, exist_ok=True)
    rows, previews = [], []
    elapsed = 0.0
    for index, record in enumerate(records):
        # The helper's normalized target is deliberately unused. Its raw
        # metre-valued truth is never normalized with the benchmark's stats.
        sample = load_numpy_sample(source, record, image_size=image_size,
                                   normalization=session["normalization"])
        if getattr(session.get("device"), "type", None) == "cuda":
            import torch
            torch.cuda.synchronize(session["device"])
        start = time.perf_counter()
        native = np.asarray(sample_heightmaps(session, sample["image"], float(record["extent_m"]), seed=seed)[0])
        if getattr(session.get("device"), "type", None) == "cuda":
            torch.cuda.synchronize(session["device"])
        elapsed += time.perf_counter() - start
        if native.shape != (native_size, native_size):
            raise ValueError("Inference output differs from checkpoint native target grid")
        prediction = resample_prediction(native, frozen["request"]["height_size"])
        origin = record.get("source") or {}
        row = {"sample_id": record["sample_id"], "terrain_id": record["terrain_id"],
               "group_id": record["group_id"], "view_id": str(record["view_id"]), "style_id": record["style_id"],
               "family": str(origin.get("family", "unknown")), "layout": str(origin.get("layout", "legacy_or_unknown")),
               "camera_band": _camera_band(record)}
        row.update(height_metrics(prediction, sample["height_m"], sample["valid_mask"],
                                  extent_m=float(record["extent_m"]), visible_mask=sample["visible_mask"]))
        row.update(shoreline_metrics(prediction, sample["height_m"], sample["valid_mask"],
                                     extent_m=float(record["extent_m"]), water_level_m=record.get("water_level_m"),
                                     boundary_tolerance_m=frozen["request"]["boundary_tolerance_m"]))
        if water_topology:
            from .island_water import water_topology_metrics
            row.update(water_topology_metrics(prediction, sample["height_m"], sample["valid_mask"],
                extent_m=float(record["extent_m"]), water_level_m=record.get("water_level_m")))
            camera = record.get("camera", {})
            row.update(camera_pair_id=str(camera.get("camera_pair_id", "")), distance_role=camera.get("distance_role", ""),
                       height_sha256=record["height_sha256"],
                       base_recipe=origin.get("base_geometry_recipe", origin.get("geometry_recipe", "legacy")))
        rows.append(row)
        if index < save_predictions:
            relative = f"prediction_{index:04d}.npz"
            np.savez_compressed(output / relative, native_prediction_m=native, prediction_m=prediction,
                                target_m=sample["height_m"].squeeze(), image=sample["image"],
                                valid_mask=sample["valid_mask"].squeeze(), visible_mask=sample["visible_mask"].squeeze(),
                                extent_m=np.float64(record["extent_m"]),
                                water_level_m=np.float64(np.nan if record.get("water_level_m") is None else record["water_level_m"]))
            previews.append({"sample_id": record["sample_id"], "prediction_path": relative})
    with (output / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {"schema_version": 1, "protocol": PROTOCOL, "status": "complete", "family": "unet",
              "profile": config["profile"], "candidate_name": candidate_name,
              "split": frozen["request"]["split"], "request": request,
              "checkpoint": str(Path(checkpoint_path).resolve()), "training_dataset_dir": str(training_root),
              "benchmark_dir": frozen["output_dir"], "output_dir": str(output),
              "training_separation": separation, "metrics": _aggregate(rows),
              "breakdown": {key: _groups(rows, key) for key in ("terrain_id", "style_id", "view_id", "family", "layout", "camera_band")},
              "sampling_seconds_per_image": elapsed / len(rows), "previews": previews,
              "resolution": {"native_height_size": native_size,
                             "benchmark_height_size": frozen["request"]["height_size"],
                             "resampling": RESAMPLING, "adds_detail": False},
              "note": "Same physical truth and RGB for every candidate. Each checkpoint decodes with its own training normalization. "
                      "Interpolation to the common grid adds no inferred detail. No automatic active-model selection."}
    report["files"] = {"per_sample.csv": sha256_file(output / "per_sample.csv")}
    report["files"].update({row["prediction_path"]: sha256_file(output / row["prediction_path"]) for row in previews})
    write_json(receipt_path, report)
    return verify_geometry_evaluation(report)


def compare_geometry_benchmarks(reports, output_dir=None):
    """Compare identical frozen suites; rank validation only, never test."""
    if isinstance(reports, dict):
        named = list(reports.items())
    else:
        named = [(report.get("candidate_name", f"candidate_{i}"), report) for i, report in enumerate(reports)]
    if not named or len({name for name, _ in named}) != len(named):
        raise ValueError("Supply one or more uniquely named benchmark reports")
    checked = [(str(name), verify_geometry_evaluation(report)) for name, report in named]
    benchmark = checked[0][1]["request"]["benchmark_request"]
    for _, report in checked:
        if (report["request"]["benchmark_request"] != benchmark or
                report["request"].get("water_topology") != checked[0][1]["request"].get("water_topology")):
            raise ValueError("Cannot compare different frozen benchmark inputs or metric protocols")
        if report["request"]["seed"] != checked[0][1]["request"]["seed"]:
            raise ValueError("Cannot compare different fixed inference seeds")
    rows = [{"candidate": name, "checkpoint": report["checkpoint"],
             "checkpoint_sha256": report["request"]["checkpoint_sha256"],
             "training_dataset_fingerprint": report["request"]["training_dataset_fingerprint"],
             "native_height_size": report["request"]["native_height_size"],
             "model_image_size": report["request"]["model_image_size"], **report["metrics"]}
            for name, report in checked]
    reference_name, reference_report = checked[0]
    paired = {}
    for name, report in checked[1:]:
        terrains = sorted(report["breakdown"]["terrain_id"])
        deltas = {terrain: report["breakdown"]["terrain_id"][terrain]["rmse_m"] -
                  reference_report["breakdown"]["terrain_id"][terrain]["rmse_m"] for terrain in terrains}
        paired[name] = {"reference": reference_name, "mean_delta_rmse_m": float(np.mean(list(deltas.values()))),
                        "candidate_terrain_wins": sum(value < 0 for value in deltas.values()),
                        "terrain_count": len(terrains), "per_terrain_delta_rmse_m": deltas,
                        "interpretation": "Candidate minus reference; negative is lower error. One set of fitted checkpoints, not training-seed uncertainty."}
    result = {"schema_version": 1, "protocol": PROTOCOL, "benchmark_id": checked[0][1]["request"]["benchmark_id"],
              "benchmark_request": benchmark, "split": benchmark["split"], "rows": rows,
              "paired_differences": paired,
              "ranking_by_val_rmse": ([row["candidate"] for row in sorted(rows, key=lambda row: row["rmse_m"])]
                                      if benchmark["split"] == "val" else None),
              "automatic_selection": None,
              "note": "Ranking is validation-only and does not change active selection. Test results are descriptive, not a selection signal."}
    if output_dir is not None:
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        path = output / "comparison.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != result:
            raise FileExistsError("Comparison already exists for different results; choose a new output_dir")
        write_json(path, result)
    return result


def plot_geometry_benchmark(report, max_previews=3):
    """RGB / fixed physical target / common-grid prediction / height error."""
    import matplotlib.pyplot as plt
    verified = verify_geometry_evaluation(report)
    if isinstance(max_previews, bool) or not isinstance(max_previews, int) or max_previews < 1:
        raise ValueError("max_previews must be a positive integer")
    previews = verified["previews"][:max_previews]
    if not previews:
        raise ValueError("This report contains no saved numerical previews")
    figure, axes = plt.subplots(len(previews), 4, figsize=(15, 3.7 * len(previews)), squeeze=False,
                               constrained_layout=True)
    for row_axes, preview in zip(axes, previews):
        with np.load(_file(verified["output_dir"], preview["prediction_path"]), allow_pickle=False) as arrays:
            target, prediction = arrays["target_m"], arrays["prediction_m"]
            valid = arrays["valid_mask"].astype(bool)
            extent = float(arrays["extent_m"])
            spacing = extent / (target.shape[0] - 1)
            edges = (-spacing / 2, extent + spacing / 2, extent + spacing / 2, -spacing / 2)
            image = arrays["image"].transpose(1, 2, 0)
            low = min(float(target[valid].min()), float(prediction[valid].min()))
            high = max(float(target[valid].max()), float(prediction[valid].max()))
            error = np.where(valid, prediction - target, np.nan)
            limit = max(float(np.nanmax(np.abs(error))), 1e-6)
            row_axes[0].imshow(image)
            row_axes[0].set(title="Model RGB input")
            row_axes[0].axis("off")
            for axis, field, title in zip(row_axes[1:3], (target, prediction), ("Fixed target", "Prediction")):
                mapped = axis.imshow(np.where(valid, field, np.nan), cmap="terrain", vmin=low, vmax=high,
                                     extent=edges)
                axis.set(title=title, xlabel="X, m", ylabel="Distance from far edge, m", xlim=(0, extent), ylim=(extent, 0))
            figure.colorbar(mapped, ax=list(row_axes[1:3]), label="Height, m", shrink=0.8)
            mapped = row_axes[3].imshow(error, cmap="RdBu_r", vmin=-limit, vmax=limit, extent=edges)
            row_axes[3].set(title="Prediction − target", xlabel="X, m", ylabel="Distance from far edge, m",
                            xlim=(0, extent), ylim=(extent, 0))
            figure.colorbar(mapped, ax=row_axes[3], label="Error, m", shrink=0.8)
    native = verified["request"]["native_height_size"]
    common = verified["request"]["benchmark_request"]["height_size"]
    figure.suptitle(f"{verified['candidate_name']}: native {native}×{native} → common {common}×{common}; interpolation adds no detail")
    return figure


def plot_geometry_comparison(comparison):
    """Compact quantitative comparison for the sequential experiment notebook."""
    import matplotlib.pyplot as plt
    rows = comparison["rows"]
    if not rows:
        raise ValueError("No benchmark comparison rows")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    labels = [row["candidate"] for row in rows]
    for axis, metric, label in zip(axes, ("rmse_m", "normal_error_deg", "shoreline_f1"),
                                   ("Height RMSE, m ↓", "Normal error, ° ↓", "Shoreline F1 ↑")):
        values = [row.get(metric) for row in rows]
        valid = [(i, value) for i, value in enumerate(values) if value is not None]
        if valid:
            bars = axis.bar([i for i, _ in valid], [value for _, value in valid], color="#2472B3")
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        for i, value in enumerate(values):
            if value is None:
                axis.text(i, 0.04, "N/A", transform=axis.get_xaxis_transform(), ha="center")
        axis.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        axis.set(title=label, ylim=(0, None))
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
        if metric == "shoreline_f1":
            axis.set_ylim(0, 1.12)
    figure.suptitle(f"Frozen {comparison['split']} benchmark · equal terrain weights · common physical target grid")
    return figure
