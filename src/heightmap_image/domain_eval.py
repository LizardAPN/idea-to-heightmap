"""Paired evaluation under controlled, geometry-preserving RGB shifts.

These transforms test palette/contrast/fog robustness, not generalization to
all artistic renderers or AI image generators. They never consume depth or
height labels. Models remain frozen; held-out targets are used only for metrics.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import ImageTerrainDataset, dataset_fingerprint, load_numpy_sample, preprocess_image, sha256_file
from .evaluation import balanced_indices, resolve_sampling_request, write_json
from .metrics import aggregate_by_terrain, height_metrics

STYLE_TRANSFORMS = ("posterize", "warm_palette", "grayscale", "fog")
TRANSFORM_VERSION = "rgb-appearance-shifts-v1"


def external_style_transforms(image, mode="posterize") -> Image.Image:
    """Return a new RGB PIL image with exactly the same pixel geometry.

    Input is PIL, HWC uint8, or HWC float in [0,1]. Fog is an image-space
    vertical veil, not a depth-aware physical atmosphere simulation.
    """
    if mode not in STYLE_TRANSFORMS:
        raise ValueError(f"mode must be one of {STYLE_TRANSFORMS}")
    if isinstance(image, Image.Image):
        source = image.convert("RGB").copy()
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3 or min(array.shape[:2]) < 2:
            raise ValueError("Expected HWC RGB input")
        if array.dtype != np.uint8:
            if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError("RGB input must be uint8 or finite floats in [0,1]")
            array = np.rint(array*255).astype(np.uint8)
        source = Image.fromarray(array.copy())
    if mode == "posterize":
        return ImageOps.posterize(source, bits=3)
    if mode == "grayscale":
        return ImageOps.grayscale(source).convert("RGB")
    rgb = np.asarray(source).astype(np.float32)/255.
    if mode == "warm_palette":
        transformed = rgb*np.array([1.12, .94, .79], dtype=np.float32)+np.array([.035, .012, 0.], dtype=np.float32)
    else:
        amount = (.15+.50*np.linspace(1, 0, rgb.shape[0], dtype=np.float32))[:, None, None]
        transformed = rgb*(1-amount)+np.array([.76, .81, .85], dtype=np.float32)*amount
    return Image.fromarray(np.rint(np.clip(transformed, 0, 1)*255).astype(np.uint8))


def _verify_cached(output, report, request):
    output = Path(output).resolve()
    if report.get("request") != request:
        raise FileExistsError("Style evaluation directory belongs to another request")
    files = report.get("files")
    if not isinstance(files, dict) or "per_sample.csv" not in files:
        raise ValueError("Style evaluation has no complete artifact manifest")
    for relative, digest in files.items():
        path = (output/relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(output) or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Style evaluation artifact integrity failed: {relative}")
    result = copy.deepcopy(report)
    result["output_dir"] = str(output)
    return result


def _save_comparison(path, sample, changed_rgb, original, changed, mode, baseline_metrics, changed_metrics):
    import matplotlib.pyplot as plt
    target = sample["height_m"].squeeze()
    valid = sample["valid_mask"].squeeze()
    arrays = [target, original, changed]
    low = min(float(a[valid].min()) for a in arrays)
    high = max(float(a[valid].max()) for a in arrays)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8), constrained_layout=True)
    axes[0].imshow(sample["rgb"])
    axes[1].imshow(changed_rgb)
    axes[0].set_title("Исходный RGB")
    axes[1].set_title(f"RGB: {mode}")
    extent = float(sample["extent_m"])
    for ax, array, title in zip(axes[2:], arrays, ("Эталон", "Базовый прогноз", "После изменения RGB")):
        artist = ax.imshow(np.where(valid, array, np.nan), cmap="terrain", vmin=low, vmax=max(high, low+1e-5),
                           extent=(-extent/2, extent/2, -extent/2, extent/2), origin="upper")
        ax.set_title(title)
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(artist, ax=list(axes[2:]), shrink=.75, label="Высота, м")
    fig.suptitle(f"{sample['sample_id']}\nRMSE: {baseline_metrics['rmse_m']:.2f} → {changed_metrics['rmse_m']:.2f} м")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_style_domain(checkpoint_path, dataset_dir=None, *, split="test", style="posterize",
                          max_samples=8, seed=101, output_dir=None, device="auto",
                          sampling_steps=None, guidance_scale=None, sample_ids=None,
                          save_previews=None):
    """Compare original and shifted held-out RGB with identical sampling noise.

    Use ``val`` while choosing settings and a separate final ``test`` once.
    This is an evaluation only: no parameters, training targets, or dataset
    normalization are changed. Runtime imports/download policy is inherited
    from the normal frozen-checkpoint inference path.

    Explicit ``sample_ids`` take precedence over ``max_samples`` and must all
    belong to the requested split. ``save_previews=None`` preserves the legacy
    all-preview output; an integer, including zero, bounds saved NPZ/figures
    without changing the cases used for metrics.
    """
    if split not in ("val", "test") or style not in STYLE_TRANSFORMS:
        raise ValueError("Choose a held-out split and a documented RGB transform")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if save_previews is not None and (isinstance(save_previews, bool) or not isinstance(save_previews, int) or save_previews < 0):
        raise ValueError("save_previews must be a nonnegative integer or None")
    from .inference import load_inference, sample_heightmaps
    session = load_inference(checkpoint_path, device)
    config = session["config"]
    root = Path(dataset_dir or config["data"]["root"]).resolve()
    fingerprint = dataset_fingerprint(root)
    if fingerprint != session["checkpoint"]["data_fingerprint"]:
        raise ValueError("Style evaluation requires the checkpoint's original held-out dataset")
    dataset = ImageTerrainDataset(root, split=split, image_size=config["data"]["image_size"], augment=False)
    if tuple(dataset.shape) != (config["data"]["height_size"],)*2:
        raise ValueError("Target height grid differs from checkpoint")
    if sample_ids is None:
        indices = balanced_indices(dataset.rows, max_samples)
    else:
        # Shared identity validation, with no model or Torch import.
        from .unet_evaluation import _requested_indices
        indices = _requested_indices(dataset.rows, sample_ids)
    if not indices:
        raise ValueError("Selected split has no samples")
    steps, guidance = resolve_sampling_request(config, sampling_steps, guidance_scale)
    output = Path(output_dir or Path(checkpoint_path).parent.parent/f"domain_{split}_{style}").resolve()
    request = {"checkpoint_sha256": session["checkpoint_sha256"], "data_fingerprint": fingerprint,
               "split": split, "style_transform": style, "transform_version": TRANSFORM_VERSION,
               "sample_ids": [dataset.rows[i]["sample_id"] for i in indices], "seed": seed,
               "sampling_steps": steps, "guidance_scale": guidance}
    if save_previews is not None:
        request["save_previews"] = save_previews
    receipt = output/"domain_evaluation.json"
    if receipt.exists():
        return _verify_cached(output, json.loads(receipt.read_text(encoding="utf-8")), request)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete or unrelated style evaluation exists; choose another output_dir")
    output.mkdir(parents=True, exist_ok=True)
    baseline_rows, altered_rows, delta_rows, csv_rows, previews = [], [], [], [], []
    for position, index in enumerate(indices):
        row = dataset.rows[index]
        sample = load_numpy_sample(root, row, image_size=config["data"]["image_size"])
        altered_rgb = external_style_transforms(sample["rgb"], style)
        altered_image = preprocess_image(altered_rgb, config["data"]["image_size"])
        original = sample_heightmaps(session, sample["image"], sample["extent_m"], seed=seed,
                                     sampling_steps=steps, guidance_scale=guidance)[0]
        changed = sample_heightmaps(session, altered_image, sample["extent_m"], seed=seed,
                                    sampling_steps=steps, guidance_scale=guidance)[0]
        arguments = {"extent_m": float(sample["extent_m"]), "visible_mask": sample["visible_mask"]}
        base_metrics = height_metrics(original, sample["height_m"], sample["valid_mask"], **arguments)
        altered_metrics = height_metrics(changed, sample["height_m"], sample["valid_mask"], **arguments)
        identity = {"terrain_id": row["terrain_id"], "sample_id": row["sample_id"]}
        baseline_rows.append({**identity, **base_metrics})
        altered_rows.append({**identity, **altered_metrics})
        valid = sample["valid_mask"].squeeze()
        shift = float(np.abs(original[valid]-changed[valid]).mean())
        delta_rows.append({**identity, "mae_m": shift})
        csv_rows.append({**identity, "source_style": row["style_id"], "shift": style, "seed": seed,
                         "prediction_change_mae_m": shift,
                         **{"baseline_"+key: value for key, value in base_metrics.items()},
                         **{"altered_"+key: value for key, value in altered_metrics.items()}})
        if save_previews is None or position < save_previews:
            stem = f"pair_{position:04d}"
            np.savez_compressed(output/(stem+".npz"), baseline_m=original, altered_m=changed,
                                target_m=sample["height_m"].squeeze(), valid_mask=valid,
                                visible_mask=sample["visible_mask"].squeeze(), extent_m=sample["extent_m"])
            altered_rgb.save(output/(stem+"_rgb.png"))
            _save_comparison(output/(stem+".png"), sample, altered_rgb, original, changed, style, base_metrics, altered_metrics)
            previews.append({"sample_id": row["sample_id"], "figure_path": stem+".png",
                             "prediction_path": stem+".npz", "altered_image_path": stem+"_rgb.png"})
    with (output/"per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    baseline, altered = aggregate_by_terrain(baseline_rows), aggregate_by_terrain(altered_rows)
    report = {"schema_version": 1, "request": request, "family": config["family"], "profile": config["profile"],
              "baseline_metrics": baseline, "altered_metrics": altered,
              "rmse_change_m": altered["rmse_m"]-baseline["rmse_m"],
              "prediction_change_mae_m": aggregate_by_terrain(delta_rows)["mae_m"],
              "previews": previews, "output_dir": str(output),
              "files": {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()},
              "note": "Controlled RGB appearance shift only, not a new artist/AI domain. Same image geometry and noise seed; labels only in metrics. Visibility is the original geometric mask, not fog perceptibility. Smoke scores do not establish learned quality."}
    write_json(receipt, report)
    return report
