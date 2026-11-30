"""Image-conditioned sampling and metric, reproducible Unity exports."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from heightmap_data.download import sha256_file
from heightmap_ml.diffusion import DiffusionSchedule
from heightmap_ml.export import export_unity
from .data import preprocess_image
from .diffusion import image_ddim_sample
from .models import build_system
from .training import choose_device, load_checkpoint, write_json


def _read_checkpoint(checkpoint_path):
    checkpoint_path = Path(checkpoint_path).resolve()
    digest = sha256_file(checkpoint_path)
    state = load_checkpoint(checkpoint_path)
    if sha256_file(checkpoint_path) != digest:
        raise ValueError("Checkpoint changed while it was being loaded")
    return checkpoint_path, state, digest


def _session_from_state(checkpoint_path, state, digest, device, local_dino_repo=None):
    if state["phase"] != "train":
        raise ValueError("A VAE-only checkpoint cannot generate terrain from an image")
    scale = float(state["latent_scale"])
    norm = state["normalization"]
    if (not math.isfinite(scale) or scale <= 0 or not math.isfinite(float(norm["mean_m"]))
            or not math.isfinite(float(norm["std_m"])) or norm["std_m"] <= 0):
        raise ValueError("Invalid checkpoint normalization or latent scale")
    config = state["config"]
    config["encoder"]["allow_download"] = False
    if local_dino_repo is not None:
        config["encoder"]["local_repo"] = str(local_dino_repo)
    device = choose_device(device)
    system = build_system(config, initialize_pretrained=False).to(device)
    system.load_state_dict(state["model"], strict=True)
    if system.vae is not None:
        system.vae.requires_grad_(False)
    if state["ema"] is not None:
        parameters = dict(system.named_parameters())
        expected_ema = {name for name, parameter in parameters.items() if parameter.requires_grad}
        if not isinstance(state["ema"], dict) or set(state["ema"]) != expected_ema:
            raise ValueError("Checkpoint EMA is incomplete or contains unexpected parameter names")
        with torch.no_grad():
            for name, value in state["ema"].items():
                if name not in parameters or parameters[name].shape != value.shape:
                    raise ValueError("Checkpoint contains an incompatible EMA parameter")
                parameters[name].copy_(value.to(device))
    system.eval().requires_grad_(False)
    schedule = DiffusionSchedule(config["diffusion"]["timesteps"], config["diffusion"]["schedule"]).to(device)
    return {"system": system, "schedule": schedule, "device": device, "config": config,
            "normalization": norm, "latent_scale": scale, "checkpoint": state,
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": digest}


def load_inference(checkpoint_path, device="auto", *, local_dino_repo=None):
    path, state, digest = _read_checkpoint(checkpoint_path)
    return _session_from_state(path, state, digest, device, local_dino_repo)


@torch.no_grad()
def sample_heightmaps(session, image, extent_m, *, seed=42, sampling_steps=None, guidance_scale=None,
                      geometry=None, null_image=False):
    """Return [B,H,W] float32 metres. Inputs are RGB [0,1], never target-derived."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(np.ascontiguousarray(image))
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(session["device"], dtype=torch.float32)
    if geometry is not None:
        geometry = torch.as_tensor(geometry, device=session["device"], dtype=torch.float32)
        if geometry.ndim == 3:
            geometry = geometry.unsqueeze(0)
        raise ValueError("This checkpoint trainer is RGB-only. Geometry must first be included in a separately trained ablation.")
    system, config = session["system"], session["config"]
    from .evaluation import resolve_sampling_request
    steps, guidance = resolve_sampling_request(config, sampling_steps, guidance_scale)
    condition = system.encode_condition(image, extent_m)
    if null_image:
        from .models import unconditional_condition
        condition = unconditional_condition(condition)
    size = config["data"]["height_size"]
    if system.family == "unet":
        normalized = system.regress(condition, size)
    else:
        normalized = image_ddim_sample(system, session["schedule"], condition,
                    system.noise_shape(image.shape[0], size), steps=steps, guidance_scale=guidance,
                    generator=torch.Generator(device=session["device"]).manual_seed(seed))
        if system.uses_latent:
            normalized = system.vae.decode(normalized / session["latent_scale"])
    height = normalized.float() * session["normalization"]["std_m"] + session["normalization"]["mean_m"]
    if height.shape != (image.shape[0], 1, size, size) or not torch.isfinite(height).all():
        raise FloatingPointError("Invalid generated terrain shape or nonfinite heights")
    return height[:, 0].cpu().numpy()


def _save_node_preview(height, path, extent_m, title):
    """Export a node-centred figure without changing the notebook's backend."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LightSource
    from matplotlib.figure import Figure
    height = np.asarray(height)
    spacing = float(extent_m)/(height.shape[0]-1)
    # imshow extent refers to pixel edges; grid samples lie at 0 and extent_m.
    edges = (-spacing/2, extent_m+spacing/2, extent_m+spacing/2, -spacing/2)
    figure = Figure(figsize=(11, 4.7), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    plotted = axes[0].imshow(height, cmap="terrain", extent=edges)
    figure.colorbar(plotted, ax=axes[0], label="Height, m")
    shade = LightSource(azdeg=315, altdeg=45).hillshade(height, dx=spacing, dy=spacing)
    axes[1].imshow(shade, cmap="gray", extent=edges, vmin=0, vmax=1)
    for axis, name in zip(axes, ("Height", "Hillshade")):
        axis.set(title=name, xlabel="X, m", ylabel="Distance from far edge, m",
                 xlim=(0, extent_m), ylim=(extent_m, 0))
    figure.suptitle(title)
    figure.savefig(path, dpi=130)
    figure.clear()


def _verify_generation_cache(output, receipt, request, request_hash):
    """A receipt must enumerate all expected artifacts and the actual request."""
    if receipt.get("schema_version") != 2:
        raise ValueError("Old generation receipt lacks complete inference provenance; choose a new output directory")
    if receipt.get("request") != request or receipt.get("request_hash") != request_hash:
        raise FileExistsError("This output directory belongs to another generation request")
    variants, files = receipt.get("variants"), receipt.get("files")
    if not isinstance(variants, list) or [row.get("seed") for row in variants] != request["seeds"]:
        raise ValueError("Cached variants differ from the requested seeds")
    expected_files = {"reference.png", "model_input.png"}
    for seed in request["seeds"]:
        expected_files.update(f"seed_{seed}/{name}" for name in ("height_m.npy", "heightmap.raw", "unity.json", "preview.png"))
    if not isinstance(files, dict) or set(files) != expected_files:
        raise ValueError("Generation receipt has missing or unexpected artifact hashes")
    actual_files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual_files != expected_files | {"generation.json"}:
        raise ValueError("Generation directory has missing or unrelated files")
    for filename, digest in files.items():
        path = (output/filename).resolve()
        if (not path.is_relative_to(output) or not path.is_file() or not isinstance(digest, str)
                or len(digest) != 64 or sha256_file(path) != digest):
            raise ValueError(f"Generated output integrity failed: {filename}")
    for row, seed in zip(variants, request["seeds"]):
        if row.get("height_path") != f"seed_{seed}/height_m.npy" or row.get("raw_path") != f"seed_{seed}/heightmap.raw":
            raise ValueError("Cached variant paths differ from the seed layout")
        height = np.load(output/row["height_path"], allow_pickle=False)
        if height.shape != (request["height_size"],)*2 or not np.isfinite(height).all():
            raise ValueError("Cached heightmap has invalid dimensions or values")
        metadata = json.loads((output/f"seed_{seed}/unity.json").read_text(encoding="utf-8"))
        if metadata != row.get("metadata"):
            raise ValueError("Cached Unity metadata differs from the generation receipt")
        size = request["unity_resolution"]
        if (metadata.get("width") != size or metadata.get("height") != size
                or (output/row["raw_path"]).stat().st_size != size*size*2
                or not math.isclose(float(metadata["terrain_size_x_m"]), request["extent_m"], rel_tol=1e-6)):
            raise ValueError("Cached RAW dimensions or physical extent are inconsistent")
    return receipt


def generate_from_image(checkpoint_path, image_path, output_dir, *, extent_m=1024., seeds=(42, 43, 44),
                        device="auto", sampling_steps=None, guidance_scale=None, unity_resolution=None,
                        local_dino_repo=None):
    """Generate several variants, save NPY + RAW + metadata and an RGB receipt.

    Repeating exactly the same request reuses verified outputs. Changed requests
    never overwrite previous results. An arbitrary reference has no target DEM,
    so this function never reports a fabricated reconstruction accuracy.
    """
    image_path, output = Path(image_path).resolve(), Path(output_dir).resolve()
    if isinstance(extent_m, bool) or not image_path.is_file() or not math.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("Provide an existing image and a positive physical extent")
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**63 for s in seeds):
        raise ValueError("Provide distinct integer seeds in [0,2**63)")
    checkpoint_path, checkpoint, checkpoint_digest = _read_checkpoint(checkpoint_path)
    if checkpoint["phase"] != "train":
        raise ValueError("A VAE-only checkpoint cannot generate terrain from an image")
    from .evaluation import resolve_sampling_request
    actual_steps, actual_guidance = resolve_sampling_request(checkpoint["config"], sampling_steps, guidance_scale)
    height_size = checkpoint["config"]["data"]["height_size"]
    unity_size = max(33, 2**math.ceil(math.log2(height_size-1))+1) if unity_resolution is None else unity_resolution
    if (isinstance(unity_size, bool) or not isinstance(unity_size, int) or not 33 <= unity_size <= 4097
            or (unity_size-1) & (unity_size-2)):
        raise ValueError("Unity resolution must be 2^n+1 in [33,4097]")
    request = {"checkpoint_sha256": checkpoint_digest, "image_sha256": sha256_file(image_path),
               "extent_m": float(extent_m), "seeds": seeds, "sampling_steps": actual_steps,
               "guidance_scale": actual_guidance, "unity_resolution": unity_size,
               "height_size": height_size, "image_size": checkpoint["config"]["data"]["image_size"],
               "preprocessing": "exif_orientation_then_RGB_black_alpha_bilinear_letterbox_v1"}
    request_hash = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
    receipt_path = output / "generation.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        return _verify_generation_cache(output, receipt, request, request_hash)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Incomplete or unrelated generation directory; choose a new output directory")
    session = _session_from_state(checkpoint_path, checkpoint, checkpoint_digest, device, local_dino_repo)
    with Image.open(image_path) as source:
        # Pass the original image to shared preprocessing so EXIF rotation and
        # alpha treatment are not lost by an earlier convert("RGB").
        image = preprocess_image(source, session["config"]["data"]["image_size"])
        rgb = ImageOps.exif_transpose(source)
        if "A" in rgb.getbands():
            rgba = rgb.convert("RGBA")
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba)
        rgb = rgb.convert("RGB")
        if sha256_file(image_path) != request["image_sha256"]:
            raise ValueError("Reference image changed during loading")
        output.mkdir(parents=True, exist_ok=True)
        rgb.save(output / "reference.png")
        Image.fromarray(np.rint(image.transpose(1, 2, 0)*255).astype(np.uint8)).save(output/"model_input.png")
    variants = []
    for seed in seeds:
        height = sample_heightmaps(session, image, extent_m, seed=seed,
                                  sampling_steps=actual_steps, guidance_scale=actual_guidance)[0]
        directory = output / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=False)
        np.save(directory / "height_m.npy", height, allow_pickle=False)
        spacing = float(extent_m) / (height.shape[0] - 1)
        metadata = export_unity(height, directory, resolution_m=spacing, size=unity_size)
        _save_node_preview(height, directory / "preview.png", extent_m,
                           title=f"{session['config']['family']} | seed {seed} | extent {extent_m:g} m")
        variants.append({"seed": seed, "height_path": f"seed_{seed}/height_m.npy",
                         "raw_path": f"seed_{seed}/heightmap.raw", "metadata": metadata})
    files = {path.relative_to(output).as_posix(): sha256_file(path) for path in sorted(output.rglob("*")) if path.is_file()}
    receipt = {"schema_version": 2, "request": request, "request_hash": request_hash,
               "family": session["config"]["family"], "profile": session["config"]["profile"],
               "orientation": "row0 far/north; camera-side edge is the last row; x points right",
               "grid_convention": "node-centred, extent_m=(height_size-1)*spacing_m",
               "has_ground_truth": False, "variants": variants, "files": files,
               "seed_controls_output": session["config"]["family"] != "unet",
               "note": "Terrain candidates, not recovered geodetic truth. Smoke weights are not a trained quality model."}
    write_json(receipt_path, receipt)
    return _verify_generation_cache(output, receipt, request, request_hash)
