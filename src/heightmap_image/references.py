"""Compare frozen UNets on explicitly supplied, unlabelled reference images.

Manifest inspection has no Torch, model download or inference dependency.
Ready comparisons use the same public preprocessing, inference and Unity export
functions as the ordinary workflow. One model is resident at a time. No target
heightmap, reconstruction score or automatic winner is invented for external art.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
import unicodedata

import numpy as np
from PIL import Image, ImageOps

from .data import preprocess_image, sha256_file


REFERENCE_VERSION = "unlabelled-unet-references-v1"
PREPROCESSING = "exif_orientation_then_RGB_black_alpha_bilinear_letterbox_v1"
MAX_REFERENCE_BYTES = 32 * 1024 * 1024
MAX_SUITE_BYTES = 256 * 1024 * 1024
MAX_REFERENCE_PIXELS = 32_000_000
_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "BMP": "bmp"}
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _identifier(value, label):
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{label} must contain 1–64 ASCII letters/digits/underscores/hyphens and start with a letter or digit")
    return value


def _relative_image(root, value):
    if (not isinstance(value, str) or not value or "\x00" in value or "\\" in value
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive
            or ".." in PurePosixPath(value).parts):
        raise ValueError("Reference image must be a relative path inside the manifest directory")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Reference image escapes its manifest directory")
    if not path.is_file():
        raise FileNotFoundError(f"Configured reference image is missing: {path}")
    return path


def _check_image(path):
    size = path.stat().st_size
    if not 0 < size <= MAX_REFERENCE_BYTES:
        raise ValueError("Each reference must be a nonempty image of at most 32 MiB")
    # Inspect dimensions before decoding; verify() alone does not validate a
    # JPEG's complete pixel stream, so perform a bounded decode afterwards.
    with Image.open(path) as image:
        width, height = image.size
        if image.format not in _FORMATS:
            raise ValueError("Use a PNG, JPEG, WebP or BMP reference image")
        if min(width, height) < 8 or max(width, height) > 8192 or width * height > MAX_REFERENCE_PIXELS:
            raise ValueError("Reference dimensions must be 8–8192 per side and at most 32 million pixels")
        suffix = _FORMATS[image.format]
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Supply a single static reference image, not an animation")
        image_format = image.format
        image.verify()
    with Image.open(path) as decoded:
        if decoded.size != (width, height) or decoded.format != image_format:
            raise ValueError("Reference image changed during validation")
        decoded.load()
    return size, [width, height], suffix


def _empty_suite(manifest_path, reason):
    return {"schema_version": 1, "status": "no_external_references", "manifest_path": str(manifest_path),
            "reference_count": 0, "references": [], "suite_fingerprint": None, "reason": reason,
            "has_ground_truth": False, "external_reference_inference_completed": False,
            "external_domain_quality_measured": False}


def _inspect_manifest(manifest, manifest_path):
    """The same complete validation is used before publishing auto manifests."""
    if (not isinstance(manifest, dict) or set(manifest) != {"schema_version", "references"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or not isinstance(manifest["references"], list) or len(manifest["references"]) > 64):
        raise ValueError("Expected schema_version=1 and a references list with at most 64 entries")
    if not manifest["references"]:
        return _empty_suite(manifest_path, "empty_manifest")
    root = manifest_path.parent
    references, identifiers, total_bytes = [], set(), 0
    for item in manifest["references"]:
        if (not isinstance(item, dict) or not {"id", "image", "extent_m", "category"} <= set(item)
                or set(item) - {"id", "image", "extent_m", "category", "notes"}):
            raise ValueError("Each reference needs id, image, extent_m, category; notes is the only optional field")
        identifier = _identifier(item["id"], "Reference id")
        if identifier.casefold() in identifiers:
            raise ValueError("Reference ids must be unique, including on case-insensitive filesystems")
        identifiers.add(identifier.casefold())
        extent = item["extent_m"]
        if isinstance(extent, bool) or not isinstance(extent, (int, float)) or not math.isfinite(extent) or not 0 < extent <= 1_000_000:
            raise ValueError("extent_m must be an explicit positive number no larger than 1,000,000 metres")
        category, notes = item["category"], item.get("notes", "")
        if not isinstance(category, str) or not category.strip() or len(category) > 80:
            raise ValueError("Reference category must be a nonempty string of at most 80 characters")
        if not isinstance(notes, str) or len(notes) > 2000:
            raise ValueError("Reference notes must be a string of at most 2000 characters")
        image_path = _relative_image(root, item["image"])
        size, dimensions, suffix = _check_image(image_path)
        total_bytes += size
        if total_bytes > MAX_SUITE_BYTES:
            raise ValueError("Reference suite exceeds the 256 MiB source-image budget")
        references.append({"id": identifier, "image": image_path.relative_to(root).as_posix(),
                           "image_path": str(image_path), "source_sha256": sha256_file(image_path),
                           "source_bytes": size, "source_size_px": dimensions, "source_suffix": suffix,
                           "extent_m": float(extent), "category": category, "notes": notes})
    references.sort(key=lambda row: row["id"])
    portable = [{k: v for k, v in row.items() if k != "image_path"} for row in references]
    return {"schema_version": 1, "status": "ready", "manifest_path": str(manifest_path),
            "references": references, "reference_count": len(references), "source_bytes": total_bytes,
            "suite_fingerprint": _digest({"version": REFERENCE_VERSION, "references": portable}),
            "has_ground_truth": False, "external_reference_inference_completed": False,
            "external_domain_quality_measured": False}


def inspect_reference_suite(manifest_path):
    """Validate local reference provenance without loading Torch or a checkpoint.

    Missing manifests and valid empty suites return ``no_external_references``.
    A configured but broken image raises: it must not be silently omitted from a
    supposedly complete comparison. The fingerprint contains image bytes, extent
    and annotations, not absolute machine paths.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.exists():
        return _empty_suite(manifest_path, "missing_manifest")
    if not manifest_path.is_file() or manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError("Reference manifest must be a JSON file of at most 1 MiB")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return _inspect_manifest(manifest, manifest_path)


def create_reference_manifest(manifest_path, image_dir, *, extent_m, category="unlabelled"):
    """Create a validated manifest once from local images, or preserve an existing one.

    Files directly inside ``image_dir`` are considered, without recursion. Extent
    is an explicit requested terrain width, not a measurement inferred from RGB.
    Existing manifests own their per-image settings: changing auto-discovery
    parameters never edits them. Empty folders create no JSON or placeholder.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    if manifest_path.exists():
        return {**inspect_reference_suite(manifest_path), "manifest_created": False, "manifest_source": "existing"}
    image_dir = Path(image_dir).expanduser().resolve()
    if not image_dir.is_relative_to(manifest_path.parent):
        raise ValueError("image_dir must be inside the reference manifest directory")
    if not image_dir.exists():
        return {**_empty_suite(manifest_path, "missing_image_directory"),
                "manifest_created": False, "manifest_source": "no_images"}
    if not image_dir.is_dir():
        raise ValueError("image_dir must be a directory")
    suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted((path for path in image_dir.iterdir()
                     if path.suffix.lower() in suffixes and (path.is_file() or path.is_symlink())),
                    key=lambda path: (path.name.casefold(), path.name))
    if not images:
        return {**_empty_suite(manifest_path, "empty_image_directory"),
                "manifest_created": False, "manifest_source": "no_images"}
    entries = []
    for path in images:
        relative = path.relative_to(manifest_path.parent).as_posix()
        ascii_stem = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode()
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_stem).strip("_-")[:40] or "reference"
        # The ID is stable when image bytes change; provenance separately hashes
        # content. The relative filename digest distinguishes Unicode/slug ties.
        identifier = f"{slug}_{hashlib.sha256(relative.encode('utf-8')).hexdigest()[:12]}"
        entries.append({"id": identifier, "image": relative, "extent_m": extent_m,
                        "category": category, "notes": ""})
    manifest = {"schema_version": 1, "references": entries}
    inspected = _inspect_manifest(manifest, manifest_path)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # A same-directory temporary file plus an exclusive hard-link publication
    # makes the complete JSON visible atomically and cannot overwrite a manifest
    # concurrently created by the user or another notebook process.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest_path.parent,
                                         prefix=".reference-manifest-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, manifest_path)
        except FileExistsError:
            return {**inspect_reference_suite(manifest_path), "manifest_created": False, "manifest_source": "existing"}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {**inspected, "manifest_created": True, "manifest_source": "created_from_images"}


def _runtime_api():
    # The ordinary package preflight remains usable without PyTorch.
    from .inference import load_inference, sample_heightmaps
    return load_inference, sample_heightmaps


def _canonical_rgb(image):
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands():
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba)
    return image.convert("RGB")


def _height_statistics(height, extent_m):
    south, east = np.gradient(np.asarray(height, dtype=np.float64), extent_m / (height.shape[0] - 1))
    slope = np.hypot(south, east)
    return {"min_m": float(height.min()), "max_m": float(height.max()), "std_m": float(height.std()),
            "mean_slope": float(slope.mean()), "max_slope": float(slope.max())}


def _hillshade(height, extent_m):
    """Fixed physical illumination without per-image contrast normalization."""
    south, east = np.gradient(np.asarray(height, dtype=np.float64), extent_m / (height.shape[0] - 1))
    azimuth, altitude = np.deg2rad(315.), np.deg2rad(45.)
    light_x, light_y, light_z = np.sin(azimuth) * np.cos(altitude), np.sin(altitude), np.cos(azimuth) * np.cos(altitude)
    illumination = (-east * light_x + light_y + south * light_z) / np.sqrt(1 + east**2 + south**2)
    return np.clip(illumination, 0, 1)


def _comparison_figure(output, reference, model_names, candidates):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    heights = {name: np.load(output / candidates[name]["height_path"], allow_pickle=False) for name in model_names}
    low = min(float(h.min()) for h in heights.values())
    high = max(float(h.max()) for h in heights.values())
    high = max(high, low + 1.)
    figure = Figure(figsize=(10.5, 3.1 * len(model_names)), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(model_names), 3, squeeze=False)
    extent = reference["extent_m"]
    source = Image.open(output / f"references/{reference['id']}/reference.png")
    for row, name in enumerate(model_names):
        height = heights[name]
        spacing = extent / (height.shape[0] - 1)
        edges = (-spacing / 2, extent + spacing / 2, extent + spacing / 2, -spacing / 2)
        axes[row, 0].imshow(source)
        axes[row, 0].set_title(f"Reference · {reference['category']}", fontsize=10)
        axes[row, 0].set_axis_off()
        plotted = axes[row, 1].imshow(height, cmap="terrain", vmin=low, vmax=high, extent=edges)
        axes[row, 2].imshow(_hillshade(height, extent), cmap="gray", vmin=0, vmax=1, extent=edges)
        axes[row, 1].set_title(f"{name} · height", fontsize=10)
        axes[row, 2].set_title(f"{name} · fixed-light hillshade", fontsize=10)
        for axis in axes[row, 1:]:
            axis.set(xlim=(0, extent), ylim=(extent, 0), xlabel="X, m", ylabel="Distance from far edge, m")
    source.close()
    figure.colorbar(plotted, ax=list(axes[:, 1]), shrink=.8, label="Height, m · shared range")
    figure.suptitle(f"{reference['id']} · requested extent {extent:g} m\nUnlabelled reference: visual review, no reconstruction accuracy", fontsize=12)
    relative = f"references/{reference['id']}/comparison.png"
    figure.savefig(output / relative, dpi=120)
    figure.clear()
    return {"reference_id": reference["id"], "figure_path": relative, "display_height_range_m": [low, high]}


def _expected_files(request):
    paths = {"review_template.json"}
    for reference in request["references"]:
        prefix = f"references/{reference['id']}"
        paths.update((f"{prefix}/source.{reference['source_suffix']}", f"{prefix}/reference.png", f"{prefix}/comparison.png"))
        for model in request["checkpoints"]:
            paths.update(f"{prefix}/{model}/{filename}" for filename in ("height_m.npy", "heightmap.raw", "unity.json", "model_input.png"))
    return paths


def _verify_cache(output, report, request):
    if (report.get("schema_version") != 1 or report.get("status") != "complete"
            or report.get("request") != request or report.get("comparison_id") != _digest(request)[:16]
            or report.get("has_ground_truth") is not False or report.get("automatic_winner") is not None
            or report.get("external_domain_quality_measured") is not False
            or report.get("height_statistics_are_accuracy_metrics") is not False):
        raise ValueError("Reference comparison receipt is inconsistent with the requested experiment")
    expected = _expected_files(request)
    if not isinstance(report.get("files"), dict) or set(report["files"]) != expected:
        raise ValueError("Reference comparison receipt has missing or unexpected artifacts")
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != expected | {"reference_comparison.json"}:
        raise ValueError("Reference comparison directory has missing or unrelated files")
    for relative, digest in report["files"].items():
        path = (output / relative).resolve()
        if not path.is_relative_to(output) or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Reference comparison artifact changed: {relative}")
    if set(report.get("models", {})) != set(request["checkpoints"]):
        raise ValueError("Cached reference model list changed")
    rows = report.get("references", [])
    if [row.get("id") for row in rows] != [row["id"] for row in request["references"]]:
        raise ValueError("Cached reference identities changed")
    previews = report.get("previews")
    if not isinstance(previews, list) or len(previews) != len(rows):
        raise ValueError("Cached reference preview list is incomplete")
    for source, result, preview in zip(request["references"], rows, previews):
        if any(result.get(key) != value for key, value in source.items()):
            raise ValueError("Cached reference provenance changed")
        prefix = f"references/{source['id']}"
        if (not isinstance(preview, dict) or preview.get("reference_id") != source["id"]
                or preview.get("figure_path") != f"{prefix}/comparison.png"):
            raise ValueError("Cached reference preview identity or path changed")
        if sha256_file(output / f"{prefix}/source.{source['source_suffix']}") != source["source_sha256"]:
            raise ValueError("Reference source bytes differ from the input provenance")
        if set(result.get("candidates", {})) != set(request["checkpoints"]):
            raise ValueError("Cached reference candidate list changed")
        low, high = math.inf, -math.inf
        for name, candidate in result["candidates"].items():
            model = report["models"][name]
            expected_paths = {"height_path": f"{prefix}/{name}/height_m.npy", "raw_path": f"{prefix}/{name}/heightmap.raw",
                              "metadata_path": f"{prefix}/{name}/unity.json", "model_input_path": f"{prefix}/{name}/model_input.png"}
            if any(candidate.get(key) != value for key, value in expected_paths.items()):
                raise ValueError("Cached candidate paths changed")
            height = np.load(output / candidate["height_path"], allow_pickle=False)
            if (model.get("family") != "unet" or model.get("checkpoint_sha256") != request["checkpoints"][name]
                    or height.shape != (model["height_size"],) * 2 or not np.isfinite(height).all()):
                raise ValueError("Cached reference height or checkpoint identity is invalid")
            if _height_statistics(height, source["extent_m"]) != candidate.get("height_statistics"):
                raise ValueError("Cached height diagnostics changed")
            low, high = min(low, float(height.min())), max(high, float(height.max()))
            metadata = json.loads((output / candidate["metadata_path"]).read_text(encoding="utf-8"))
            if (metadata != candidate.get("unity") or not math.isclose(metadata["terrain_size_x_m"], source["extent_m"], rel_tol=1e-6)
                    or (output / candidate["raw_path"]).stat().st_size != 2 * metadata["width"] * metadata["height"]):
                raise ValueError("Cached Unity export metadata is inconsistent")
        if preview.get("display_height_range_m") != [low, max(high, low + 1.)]:
            raise ValueError("Cached reference preview height range differs from its heightmaps")
    result = copy.deepcopy(report)
    result["output_dir"] = str(output)
    return result


def compare_unet_references(checkpoints, manifest_path, output_root, *, device="auto", seed=42,
                            unity_resolution=None, local_dino_repo=None):
    """Generate one deterministic candidate per reference and named UNet.

    The caller supplies trusted local checkpoints. Existing identical requests
    reuse fully verified outputs. New image bytes, model bytes, extent or notes
    produce a new comparison directory. A missing/empty suite is an explicit
    skip, never a synthetic stand-in or a claim of external-domain quality.
    """
    suite = inspect_reference_suite(manifest_path)
    if suite["status"] != "ready":
        return {**suite, "output_dir": None, "previews": [], "automatic_winner": None,
                "note": "No external references were evaluated. Add your images and an explicit manifest."}
    if not isinstance(checkpoints, Mapping) or not 1 <= len(checkpoints) <= 4:
        raise ValueError("Supply one to four named UNet checkpoints")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    if unity_resolution is not None and (type(unity_resolution) is not int or not 33 <= unity_resolution <= 4097
                                         or (unity_resolution - 1) & (unity_resolution - 2)):
        raise ValueError("Unity resolution must be 2^n+1 in [33,4097]")
    paths, folded_names = {}, set()
    for name, value in checkpoints.items():
        _identifier(name, "Model name")
        if name.casefold() in folded_names:
            raise ValueError("Model names must be unique on case-insensitive filesystems")
        folded_names.add(name.casefold())
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        paths[name] = path
    paths = dict(sorted(paths.items(), key=lambda pair: (pair[0] != "baseline", pair[0])))
    references = [{key: value for key, value in row.items() if key != "image_path"} for row in suite["references"]]
    request = {"version": REFERENCE_VERSION, "suite_fingerprint": suite["suite_fingerprint"],
               "references": references, "checkpoints": {name: sha256_file(path) for name, path in paths.items()},
               "seed": seed, "unity_resolution": unity_resolution, "preprocessing": PREPROCESSING,
               "sampling_steps": 1, "guidance_scale": 1.0}
    comparison_id = _digest(request)[:16]
    output = Path(output_root).expanduser().resolve() / comparison_id
    receipt = output / "reference_comparison.json"
    if receipt.exists():
        return _verify_cache(output, json.loads(receipt.read_text(encoding="utf-8")), request)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete reference comparison exists; choose a new output_root for a fresh attempt")
    load_inference, sample_heightmaps = _runtime_api()
    from heightmap_ml.export import export_unity

    output.mkdir(parents=True, exist_ok=True)
    for source in suite["references"]:
        prefix = output / "references" / source["id"]
        prefix.mkdir(parents=True, exist_ok=True)
        raw = Path(source["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["source_sha256"]:
            raise ValueError("Reference image changed after preflight")
        (prefix / f"source.{source['source_suffix']}").write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as image:
            _canonical_rgb(image).save(prefix / "reference.png")

    results = {reference["id"]: {**reference, "candidates": {}} for reference in references}
    models = {}
    for name, path in paths.items():
        session = load_inference(path, device, local_dino_repo=local_dino_repo)
        try:
            config = session["config"]
            if config["family"] != "unet":
                raise ValueError("This comparison is restricted to UNet; other architectures are paused")
            if session["checkpoint_sha256"] != request["checkpoints"][name]:
                raise ValueError("Checkpoint changed after reference-comparison preflight")
            height_size, image_size = config["data"]["height_size"], config["data"]["image_size"]
            unity_size = unity_resolution or max(33, 2 ** math.ceil(math.log2(height_size - 1)) + 1)
            models[name] = {"family": "unet", "checkpoint_sha256": session["checkpoint_sha256"],
                            "data_fingerprint": session["checkpoint"]["data_fingerprint"],
                            "config_fingerprint": session["checkpoint"]["config_fingerprint"],
                            "height_size": height_size, "image_size": image_size, "unity_resolution": unity_size}
            for reference in references:
                prefix = f"references/{reference['id']}/{name}"
                directory = output / prefix
                directory.mkdir(parents=True, exist_ok=False)
                with Image.open(output / f"references/{reference['id']}/source.{reference['source_suffix']}") as original:
                    image = preprocess_image(original, image_size)
                Image.fromarray(np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8)).save(directory / "model_input.png")
                heights = np.asarray(sample_heightmaps(session, image, reference["extent_m"], seed=seed,
                                                       sampling_steps=1, guidance_scale=1.0))
                if heights.shape != (1, height_size, height_size) or not np.isfinite(heights).all():
                    raise ValueError("Reference inference produced invalid height dimensions or nonfinite values")
                height = heights[0].astype(np.float32)
                np.save(directory / "height_m.npy", height, allow_pickle=False)
                metadata = export_unity(height, directory, resolution_m=reference["extent_m"] / (height_size - 1), size=unity_size)
                results[reference["id"]]["candidates"][name] = {
                    "height_path": f"{prefix}/height_m.npy", "raw_path": f"{prefix}/heightmap.raw",
                    "metadata_path": f"{prefix}/unity.json", "model_input_path": f"{prefix}/model_input.png",
                    "height_statistics": _height_statistics(height, reference["extent_m"]), "unity": metadata}
        finally:
            # Drop GPU/model references before loading the next model.
            del session
    previews = [_comparison_figure(output, reference, list(paths), results[reference["id"]]["candidates"])
                for reference in references]
    template = {"schema_version": 1, "comparison_id": comparison_id, "has_ground_truth": False,
                "rating_scale": "null=not reviewed; 0=poor, 1=weak, 2=mixed, 3=good, 4=strong; use notes for not applicable",
                "instruction": "Copy this template outside the immutable comparison directory before editing. Ratings are human judgments, not reconstruction metrics.",
                "references": [{"id": reference["id"], "preferred_model": None,
                                "models": {name: {"large_forms_match_visible_reference": None,
                                                   "coastline_and_basin_layout": None,
                                                   "visible_artifacts_absent": None,
                                                   "useful_unity_starting_point": None, "notes": ""}
                                           for name in paths}, "notes": ""} for reference in references]}
    _write_json(output / "review_template.json", template)
    report = {"schema_version": 1, "status": "complete", "comparison_id": comparison_id,
              "request": request, "output_dir": str(output), "reference_count": len(references),
              "model_count": len(paths), "models": models, "references": list(results.values()),
              "previews": previews, "review_template_path": "review_template.json", "has_ground_truth": False,
              "external_reference_inference_completed": True, "external_domain_quality_measured": False,
              "human_review_required": True, "automatic_winner": None,
              "seed_controls_output": False,
              "height_statistics_are_accuracy_metrics": False,
              "note": "External RGB inference and export completed. No target DEM exists here: no MAE/RMSE, quality pass, recovered metric scale or automatic winner is asserted. Extent is supplied by the user; hidden terrain remains a model proposal.",
              "files": {relative: sha256_file(output / relative) for relative in sorted(_expected_files(request))}}
    _write_json(receipt, report)
    return _verify_cache(output, report, request)
