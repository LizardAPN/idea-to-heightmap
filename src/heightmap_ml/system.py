"""One model factory and checkpoint format for training and inference."""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch

from .conditioning import CONDITION_SCHEMA
from .config import validate_experiment
from .diffusion import DiffusionSchedule
from .models import ConditionalUNet, DiT, TerrainVAE, UNetRegressor


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch build/driver or set training.device=cpu")
    return torch.device(requested)


def build_models(config: dict, device) -> tuple[torch.nn.Module, torch.nn.Module | None]:
    family, options = config["family"], dict(config["model"])
    if family == "unet":
        model = UNetRegressor(cond_channels=4, **options)
    elif family == "dit":
        model = DiT(in_channels=1, cond_channels=4, **options)
    else:
        channels = config["vae"]["latent_channels"] if family == "ldm" else 1
        model = ConditionalUNet(in_channels=channels, cond_channels=4, **options)
    vae = None
    if family == "ldm":
        vae = TerrainVAE(latent_channels=config["vae"]["latent_channels"], base_channels=config["vae"]["base_channels"]).to(device)
    return model.to(device), vae


def check_shape(config: dict, shape):
    if config["family"] == "dit":
        divisor = config["model"]["patch_size"]
    else:
        divisor = 2 ** (len(config["model"]["channel_mults"]) - 1)
        if config["family"] == "ldm":
            divisor *= 4
    if any(size % divisor for size in shape):
        raise ValueError(f"Patch dimensions {shape} must be divisible by {divisor} for this model")


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, source):
        source_state = source.state_dict()
        for name, target in self.model.state_dict().items():
            value = source_state[name]
            if target.is_floating_point():
                target.lerp_(value.detach(), 1 - self.decay)
            else:
                target.copy_(value)


def rng_state():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": {"algorithm": numpy_state[0], "keys": numpy_state[1].tolist(), "position": numpy_state[2],
                  "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    n = state["numpy"]
    np.random.set_state((n["algorithm"], np.asarray(n["keys"], dtype=np.uint32), n["position"], n["has_gauss"], n["cached_gaussian"]))
    if torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    # Plain state dictionaries only: never unpickle model instances or allowlist
    # arbitrary user classes. Checkpoints should still come from trusted runs.
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("condition_schema") != CONDITION_SCHEMA:
        raise ValueError("Unsupported checkpoint/conditioning schema")
    checkpoint["config"] = validate_experiment(checkpoint["config"])
    return checkpoint


def load_inference(checkpoint_path, device="auto"):
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint["phase"] != "train":
        raise ValueError("This is a VAE pretraining checkpoint, not a complete generator")
    device = choose_device(device)
    config = checkpoint["config"]
    model, vae = build_models(config, device)
    model.load_state_dict(checkpoint.get("ema") or checkpoint["model"])
    model.eval().requires_grad_(False)
    if vae is not None:
        vae.load_state_dict(checkpoint["vae"])
        vae.eval().requires_grad_(False)
        scale = float(checkpoint["latent_scale"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid training-derived latent scale")
    schedule = DiffusionSchedule(config["diffusion"]["timesteps"], config["diffusion"]["schedule"]).to(device)
    return {"checkpoint": checkpoint, "config": config, "model": model, "vae": vae,
            "device": device, "schedule": schedule}
