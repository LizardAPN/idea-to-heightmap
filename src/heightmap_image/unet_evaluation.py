"""UNet validation summaries and accuracy controls, without eager Torch imports.

The controls ask whether correctly matched RGB improves height accuracy over
wrong-terrain RGB and a training-only constant baseline. An image-swap output
delta alone cannot answer that question. None of these diagnostics establishes
generalization to an unlabelled external artwork.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .data import ImageTerrainDataset, dataset_fingerprint, load_normalization, load_numpy_sample, sha256_file
from .evaluation import write_json
from .metrics import aggregate_by_terrain, height_metrics

METRICS = ("mae_m", "rmse_m", "visible_rmse_m", "hidden_rmse_m", "gradient_mae", "normal_error_deg")
CONTROL_VERSION = "unet-matched-rgb-accuracy-v1"


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    return value


def _row_identities(rows):
    identities = []
    for row in rows:
        for key in ("sample_id", "terrain_id", "style_id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Every row needs a nonempty {key}")
        view = row.get("view_id")
        if isinstance(view, bool) or not isinstance(view, (str, int)) or str(view) == "":
            raise ValueError("Every row needs a view_id")
        identities.append((row["sample_id"], row["terrain_id"], str(view), row["style_id"]))
    if len({item[0] for item in identities}) != len(identities):
        raise ValueError("Dataset sample_ids must be unique")
    return identities


def balanced_diagnostic_ids(rows, max_samples=48, seed=101):
    """Choose deterministic RGB IDs while balancing terrain, view and style.

    Terrain coverage has first priority, followed by camera and appearance
    coverage. For a complete 22 x 8 x 3 grid a 48-image budget covers every
    terrain, view and style. In sparse corpora these are greedy balancing goals,
    not a promise that all combinations fit an arbitrarily small budget. The
    result is independent of input row order and does not inspect target data.
    """
    seed = _seed(seed)
    if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1):
        raise ValueError("max_samples must be a positive integer or None")
    candidates = _row_identities(rows)
    budget = len(candidates) if max_samples is None else min(max_samples, len(candidates))
    terrain_count, view_count, style_count, pair_count = Counter(), Counter(), Counter(), Counter()
    ranks = {sid: hashlib.sha256(f"{seed}\0{sid}".encode()).hexdigest() for sid, _, _, _ in candidates}
    selected = []
    for _ in range(budget):
        choice = min(candidates, key=lambda item: (
            terrain_count[item[1]], view_count[item[2]], style_count[item[3]],
            pair_count[(item[2], item[3])], ranks[item[0]], item[0]))
        sid, terrain, view, style = choice
        selected.append(sid)
        terrain_count[terrain] += 1
        view_count[view] += 1
        style_count[style] += 1
        pair_count[(view, style)] += 1
        candidates.remove(choice)
    return selected


def _requested_indices(rows, sample_ids):
    identities = _row_identities(rows)
    if isinstance(sample_ids, (str, bytes)):
        raise ValueError("sample_ids must be a sequence of distinct held-out IDs")
    try:
        selected = list(sample_ids)
    except TypeError as exc:
        raise ValueError("sample_ids must be a sequence of distinct held-out IDs") from exc
    if not selected or any(not isinstance(value, str) or not value for value in selected):
        raise ValueError("sample_ids must contain nonempty strings")
    if len(selected) != len(set(selected)):
        raise ValueError("sample_ids must not contain duplicates")
    by_id = {identity[0]: index for index, identity in enumerate(identities)}
    unknown = set(selected) - set(by_id)
    if unknown:
        raise ValueError(f"sample_ids are absent from the requested held-out split: {sorted(unknown)[:3]}")
    return [by_id[sid] for sid in selected]


def _parse_metric_rows(raw_rows, prefix=""):
    parsed = []
    for raw in raw_rows:
        row = {key: raw[key] for key in ("sample_id", "terrain_id", "style_id", "view_id", "seed") if key in raw}
        for metric in METRICS:
            value = raw.get(prefix + metric)
            if value is None:
                raise ValueError(f"CSV has no {prefix + metric} column")
            row[metric] = None if value == "" else float(value)
        # aggregate_by_terrain validates finite, nonnegative values and IDs.
        parsed.append(row)
    return parsed


def _coverage(rows):
    unique = {row["sample_id"]: row for row in rows}
    samples = list(unique.values())
    return {
        "sample_count": len(samples), "prediction_count": len(rows),
        "terrain_count": len({row["terrain_id"] for row in samples}),
        "view_ids": sorted({str(row["view_id"]) for row in samples}, key=lambda value: (len(value), value)),
        "style_ids": sorted({row["style_id"] for row in samples}),
        "sample_counts_by_view": dict(sorted(Counter(str(row["view_id"]) for row in samples).items())),
        "sample_counts_by_style": dict(sorted(Counter(row["style_id"] for row in samples).items())),
        "sample_counts_by_terrain": dict(sorted(Counter(row["terrain_id"] for row in samples).items())),
        "seeds": sorted({int(row["seed"]) for row in rows}),
    }


def _assert_macro_matches(calculated, stored):
    for metric in METRICS:
        actual, expected = calculated[metric], stored.get(metric)
        if actual is None or expected is None:
            if actual is not None or expected is not None:
                raise ValueError(f"Saved aggregate disagrees with CSV for {metric}")
        elif not math.isclose(actual, float(expected), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Saved aggregate disagrees with CSV for {metric}")
    for key in ("terrain_count", "sample_count"):
        if key in stored and calculated[key] != stored[key]:
            raise ValueError(f"Saved aggregate disagrees with CSV for {key}")


def summarize_unet_evaluation(report):
    """Verify an evaluation CSV and return equal-terrain grouped diagnostics.

    ``report`` is the dictionary returned by evaluate_experiment, with a local
    output_dir. This lightweight operation does not load weights or targets.
    Coverage counts RGB images once even when several sampling seeds exist.
    """
    if not isinstance(report, dict) or report.get("family") != "unet" or report.get("split") not in ("val", "test"):
        raise ValueError("Expected a UNet held-out evaluation report")
    if not report.get("output_dir"):
        raise ValueError("Evaluation needs a current local output_dir")
    output = Path(report["output_dir"]).resolve()
    csv_path = output / "per_sample.csv"
    digest = report.get("files", {}).get("per_sample.csv")
    if not isinstance(digest, str) or not csv_path.is_file() or sha256_file(csv_path) != digest:
        raise ValueError("Evaluation CSV checksum mismatch")
    request = report.get("request", {})
    samples, seeds = request.get("sample_ids", []), request.get("seeds", [])
    if (not isinstance(samples, list) or not samples or any(not isinstance(s, str) or not s for s in samples)
            or len(samples) != len(set(samples)) or not isinstance(seeds, list) or not seeds):
        raise ValueError("Evaluation request has invalid sample/seed identities")
    for seed in seeds:
        _seed(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation request contains repeated seeds")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    expected = {(sid, str(seed)) for sid in samples for seed in seeds}
    actual = [(row.get("sample_id"), row.get("seed")) for row in raw_rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Evaluation CSV sample/seed identities differ from request")
    identities = {}
    for row in raw_rows:
        current = (row.get("terrain_id"), row.get("view_id"), row.get("style_id"))
        if row["sample_id"] in identities and identities[row["sample_id"]] != current:
            raise ValueError("One sample has conflicting terrain/view/style identities")
        identities[row["sample_id"]] = current
    _row_identities([{**dict(zip(("terrain_id", "view_id", "style_id"), values)), "sample_id": sid}
                     for sid, values in identities.items()])
    rows = _parse_metric_rows(raw_rows)
    aggregate = aggregate_by_terrain(rows)
    _assert_macro_matches(aggregate, report.get("metrics", {}))
    grouped = {}
    for key, title in (("view_id", "by_view"), ("style_id", "by_style"), ("terrain_id", "by_terrain")):
        grouped[title] = {value: aggregate_by_terrain([row for row in rows if row[key] == value])
                          for value in sorted({row[key] for row in rows})}
    return {"schema_version": 1, "family": "unet", "split": report["split"],
            "metrics": aggregate, "coverage": _coverage(rows), **grouped,
            "csv_sha256": digest, "output_dir": str(output),
            "note": "Equal-terrain macro of per-sample errors; counts describe this evaluation, not an assumed complete dataset."}


def _mismatched_indices(rows, indices, seed):
    pairs = []
    for index in indices:
        row = rows[index]
        candidates = [i for i, other in enumerate(rows) if other["terrain_id"] != row["terrain_id"]]
        if not candidates:
            raise ValueError("Mismatched-RGB controls require at least two validation terrains")
        def score(candidate):
            other = rows[candidate]
            same_view = str(other["view_id"]) == str(row["view_id"])
            same_style = other["style_id"] == row["style_id"]
            rank = hashlib.sha256(f"{seed}\0{row['sample_id']}\0{other['sample_id']}".encode()).hexdigest()
            return (not (same_view and same_style), not same_view, not same_style, rank, other["sample_id"])
        pairs.append(min(candidates, key=score))
    return pairs


def _verify_controls_cache(output, report, request):
    if report.get("schema_version") != 1 or report.get("request") != request:
        raise FileExistsError("Control directory belongs to another request")
    if set(report.get("files", {})) != {"per_sample.csv"}:
        raise ValueError("Controls receipt has an incomplete artifact manifest")
    csv_path = output / "per_sample.csv"
    if not csv_path.is_file() or sha256_file(csv_path) != report["files"]["per_sample.csv"]:
        raise ValueError("Controls CSV checksum mismatch")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if ([row.get("sample_id") for row in rows] != request["sample_ids"]
            or [row.get("mismatched_sample_id") for row in rows] != request["mismatched_sample_ids"]
            or any(row.get("seed") != str(request["seed"]) for row in rows)):
        raise ValueError("Controls CSV identities differ from request")
    for mode in ("correct", "mismatched", "constant"):
        calculated = aggregate_by_terrain(_parse_metric_rows(rows, mode + "_"))
        _assert_macro_matches(calculated, report.get("metrics", {}).get(mode, {}))
    if report.get("coverage") != _coverage(rows):
        raise ValueError("Controls coverage disagrees with CSV")
    for mode in ("mismatched", "constant"):
        key = f"{mode}_minus_correct_rmse_m"
        expected = report["metrics"][mode]["rmse_m"] - report["metrics"]["correct"]["rmse_m"]
        value = report.get("accuracy_gaps_m", {}).get(key)
        if value is None or not math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Controls accuracy gap disagrees with CSV")
    result = copy.deepcopy(report)
    result["output_dir"] = str(output)
    return result


def evaluate_unet_controls(checkpoint_path, dataset_dir, *, sample_ids, output_dir, device="auto", seed=101):
    """Measure accuracy for matched RGB, wrong-terrain RGB and train-mean height.

    Uses only validation cases. Wrong RGB is drawn from another validation
    terrain, preferring exactly the same view/style; the target and requested
    extent remain those of the original case. A positive error gap is a measured
    result, never an automatic pass. No training, tuning or test access occurs.
    """
    seed = _seed(seed)
    from .inference import load_inference, sample_heightmaps
    session = load_inference(checkpoint_path, device)
    config = session["config"]
    if config["family"] != "unet":
        raise ValueError("Accuracy controls in this experiment are UNet-only")
    root = Path(dataset_dir).expanduser().resolve()
    fingerprint = dataset_fingerprint(root)
    if fingerprint != session["checkpoint"]["data_fingerprint"]:
        raise ValueError("Controls require the checkpoint's original held-out dataset")
    dataset = ImageTerrainDataset(root, split="val", image_size=config["data"]["image_size"], augment=False)
    if tuple(dataset.shape) != (config["data"]["height_size"],) * 2:
        raise ValueError("Target grid differs from checkpoint")
    indices = _requested_indices(dataset.rows, sample_ids)
    donors = _mismatched_indices(dataset.rows, indices, seed)
    normalization = load_normalization(root)
    for key in ("mean_m", "std_m"):
        if float(normalization[key]) != float(session["normalization"][key]):
            raise ValueError("Checkpoint and dataset normalization disagree")
    mean_m = float(normalization["mean_m"])
    request = {"version": CONTROL_VERSION, "checkpoint_sha256": session["checkpoint_sha256"],
               "data_fingerprint": fingerprint, "split": "val", "seed": seed,
               "sample_ids": [dataset.rows[index]["sample_id"] for index in indices],
               "mismatched_sample_ids": [dataset.rows[index]["sample_id"] for index in donors],
               "constant_train_mean_m": mean_m, "sampling_steps": 1, "guidance_scale": 1.0}
    output = Path(output_dir).expanduser().resolve()
    receipt = output / "controls_evaluation.json"
    if receipt.exists():
        return _verify_controls_cache(output, json.loads(receipt.read_text(encoding="utf-8")), request)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete or unrelated controls exist; choose another output_dir")
    output.mkdir(parents=True, exist_ok=True)
    csv_rows, scores = [], {key: [] for key in ("correct", "mismatched", "constant")}
    for index, donor in zip(indices, donors):
        row, donor_row = dataset.rows[index], dataset.rows[donor]
        sample = load_numpy_sample(root, row, image_size=config["data"]["image_size"])
        other = load_numpy_sample(root, donor_row, image_size=config["data"]["image_size"])
        extent = float(sample["extent_m"])
        predictions = {
            "correct": sample_heightmaps(session, sample["image"], extent, seed=seed, sampling_steps=1, guidance_scale=1.)[0],
            "mismatched": sample_heightmaps(session, other["image"], extent, seed=seed, sampling_steps=1, guidance_scale=1.)[0],
            "constant": np.full(np.asarray(sample["height_m"]).squeeze().shape, mean_m, dtype=np.float32),
        }
        identity = {key: row[key] for key in ("sample_id", "terrain_id", "view_id", "style_id")}
        saved = {**identity, "seed": seed, "mismatched_sample_id": donor_row["sample_id"],
                 "mismatched_terrain_id": donor_row["terrain_id"],
                 "mismatched_view_id": donor_row["view_id"], "mismatched_style_id": donor_row["style_id"]}
        for mode, prediction in predictions.items():
            values = height_metrics(prediction, sample["height_m"], sample["valid_mask"], extent_m=extent,
                                    visible_mask=sample["visible_mask"])
            scores[mode].append({**identity, **values})
            saved.update({mode + "_" + key: value for key, value in values.items()})
        csv_rows.append(saved)
    csv_path = output / "per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    aggregates = {mode: aggregate_by_terrain(rows) for mode, rows in scores.items()}
    report = {"schema_version": 1, "family": "unet", "profile": config["profile"], "request": request,
              "metrics": aggregates, "coverage": _coverage(csv_rows),
              "accuracy_gaps_m": {f"{mode}_minus_correct_rmse_m": aggregates[mode]["rmse_m"] - aggregates["correct"]["rmse_m"]
                                  for mode in ("mismatched", "constant")},
              "files": {"per_sample.csv": sha256_file(csv_path)}, "output_dir": str(output),
              "note": "Validation accuracy controls only. Constant uses training normalization mean. Wrong RGB keeps target extent; donors have different terrain IDs. Positive gaps are observations, not automatic quality thresholds or external-art scores."}
    write_json(receipt, report)
    return report
