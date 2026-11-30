"""Conditional sampling from a completed checkpoint without training data files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .conditioning import load_condition
from .data import resize_condition
from .export import export_unity, save_preview
from .system import load_inference


@torch.no_grad()
def predict(system, condition, *, seed=0, sampling_steps=None, guidance_scale=None):
    config, checkpoint, device = system["config"], system["checkpoint"], system["device"]
    condition = condition.to(device=device, dtype=torch.float32)
    height, width = checkpoint["data"]["shape"]
    if condition.ndim != 4 or tuple(condition.shape[1:]) != (4, height, width):
        raise ValueError("Condition shape does not match checkpoint")
    if not torch.isfinite(condition).all():
        raise ValueError("Nonfinite condition")
    if config["family"] == "unet":
        return system["model"](condition)
    guidance = config["diffusion"]["guidance_scale"] if guidance_scale is None else float(guidance_scale)
    if guidance != 1 and config["diffusion"]["cond_dropout"] == 0:
        raise ValueError("CFG requires nonzero classifier-free condition dropout during training")
    steps = config["diffusion"]["sampling_steps"] if sampling_steps is None else sampling_steps
    generator = torch.Generator(device=device).manual_seed(int(seed))
    channels = 1
    vae = system["vae"]
    if vae is not None:
        height, width = height // 4, width // 4
        channels = config["vae"]["latent_channels"]
        condition = resize_condition(condition, (height, width))
    prediction = system["schedule"].sample(system["model"], condition,
        shape=(condition.shape[0], channels, height, width), steps=steps,
        guidance_scale=guidance, generator=generator, clip_x0=None)
    if vae is not None:
        prediction = vae.decode(prediction / float(checkpoint["latent_scale"]))
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite generated heights; inspect training/checkpoint")
    return prediction


def generate(checkpoint: Path, output: Path, condition_path: Path | None = None, seed=0,
             sampling_steps=None, guidance_scale=None, device="auto", project_anchors=False,
             unity_size=None, base_height_m=None, terrain_height_m=None) -> dict:
    system = load_inference(checkpoint, device)
    saved = system["checkpoint"]
    condition = load_condition(condition_path, tuple(saved["data"]["shape"]), saved["normalization"])
    if system["config"]["family"] == "unet" and not condition[[1, 3]].any():
        raise ValueError("The deterministic U-Net needs a coarse map or anchors; use a diffusion model for unconditional samples")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Generation output is not empty: {output}; choose a new name")
    prediction = predict(system, torch.from_numpy(condition[None]), seed=seed,
                         sampling_steps=sampling_steps, guidance_scale=guidance_scale)[0, 0].cpu().numpy()
    if project_anchors:
        prediction = np.where(condition[3].astype(bool), condition[2], prediction)
    normalization = saved["normalization"]
    metres = (prediction * float(normalization["std_m"]) + float(normalization["mean_m"])).astype(np.float32)
    if not np.isfinite(metres).all():
        raise FloatingPointError("Nonfinite physical heights")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "height_m.npy", metres, allow_pickle=False)
    resolution = float(saved["data"]["resolution_m"])
    save_preview(metres, output / "preview.png", resolution)
    unity = export_unity(metres, output, resolution_m=resolution, size=unity_size,
                         base_height_m=base_height_m, terrain_height_m=terrain_height_m)
    result = {"schema_version": 1, "family": system["config"]["family"], "checkpoint": str(Path(checkpoint).resolve()),
              "seed": int(seed), "sampling_steps": sampling_steps or system["config"]["diffusion"]["sampling_steps"],
              "guidance_scale": system["config"]["diffusion"]["guidance_scale"] if guidance_scale is None else guidance_scale,
              "condition_path": str(condition_path) if condition_path else None, "anchors_projected_after_sampling": bool(project_anchors),
              "resolution_m": resolution, "height_min_m": float(metres.min()), "height_max_m": float(metres.max()),
              "output_dir": str(output.resolve()), "unity": unity,
              "scope": "Generated terrain patch; no guarantee of closed island, water depths, playability, or exact controls."}
    (output / "generation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
