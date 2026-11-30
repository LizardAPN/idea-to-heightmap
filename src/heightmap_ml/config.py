"""Validated, explicit experiment configuration; no dependency installation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import yaml


FAMILIES = ("unet", "ddpm", "ldm", "dit")

DEFAULTS = {
    "schema_version": 1,
    "seed": 42,
    "data": {"processed": "data/processed/kartverket_dtm4", "augment": True},
    "conditioning": {"coarse_factor": 32, "anchor_count": 32, "coarse_dropout": 0.15, "anchor_dropout": 0.1},
    "diffusion": {"timesteps": 1000, "schedule": "cosine", "sampling_steps": 50, "cond_dropout": 0.1, "guidance_scale": 1.5},
    "vae": {"epochs": 20, "latent_channels": 4, "base_channels": 32, "kl_weight": 1e-6, "gradient_weight": 0.05},
    "training": {
        "epochs": 100, "batch_size": 4, "learning_rate": 0.0002, "weight_decay": 0.01,
        "gradient_weight": 0.05, "amp": True, "num_workers": 0, "grad_accumulation": 1,
        "max_grad_norm": 1.0, "ema_decay": 0.999, "early_stopping_patience": 20,
        "warmup_epochs": 5, "device": "auto", "limit_train_batches": None, "limit_val_batches": None,
    },
}


def _merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name, minimum=0.0, maximum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < minimum or (strict and value == minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}: {value}")


def validate_experiment(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Experiment must be a YAML mapping")
    allowed = set(DEFAULTS) | {"family", "model", "output_dir"}
    if set(config) - allowed:
        raise ValueError(f"Unknown experiment keys: {sorted(set(config) - allowed)}")
    cfg = _merge(DEFAULTS, config)
    if cfg["schema_version"] != 1 or cfg.get("family") not in FAMILIES:
        raise ValueError(f"schema_version=1 and family in {FAMILIES} are required")
    family = cfg["family"]
    for key in ("data", "conditioning", "training", "diffusion", "vae"):
        if not isinstance(cfg[key], dict) or set(cfg[key]) - set(DEFAULTS[key]):
            raise ValueError(f"Unknown or invalid {key} options")
    _integer(cfg["seed"], "seed", 0)
    if not isinstance(cfg["data"]["processed"], str) or not cfg["data"]["processed"]:
        raise ValueError("data.processed must be a nonempty path")
    cfg.setdefault("output_dir", f"runs/{family}")
    if not isinstance(cfg["output_dir"], str) or not cfg["output_dir"]:
        raise ValueError("output_dir must be a nonempty path")
    cond, tr, diff, vae = (cfg[key] for key in ("conditioning", "training", "diffusion", "vae"))
    _integer(cond["coarse_factor"], "coarse_factor", 2)
    _integer(cond["anchor_count"], "anchor_count", 0)
    for key in ("coarse_dropout", "anchor_dropout"):
        _number(cond[key], key, maximum=1)
    for key in ("epochs", "batch_size", "grad_accumulation", "early_stopping_patience"):
        _integer(tr[key], key)
    for key in ("num_workers", "warmup_epochs"):
        _integer(tr[key], key, 0)
    for key in ("limit_train_batches", "limit_val_batches"):
        if tr[key] is not None:
            _integer(tr[key], key)
    for key in ("learning_rate", "max_grad_norm"):
        _number(tr[key], key, strict=True)
    for key in ("weight_decay", "gradient_weight"):
        _number(tr[key], key)
    _number(tr["ema_decay"], "ema_decay", maximum=0.99999)
    if tr["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if not isinstance(tr["amp"], bool) or not isinstance(cfg["data"]["augment"], bool):
        raise ValueError("amp and data.augment must be booleans")
    _integer(diff["timesteps"], "timesteps", 2)
    _integer(diff["sampling_steps"], "sampling_steps", 2)
    if diff["sampling_steps"] > diff["timesteps"] or diff["schedule"] not in ("cosine", "linear"):
        raise ValueError("Invalid diffusion schedule or sampling_steps")
    _number(diff["cond_dropout"], "cond_dropout", maximum=1)
    _number(diff["guidance_scale"], "guidance_scale")
    for key in ("epochs", "latent_channels", "base_channels"):
        _integer(vae[key], "vae." + key)
    _integer(vae["base_channels"], "vae.base_channels", 4)
    for key in ("kl_weight", "gradient_weight"):
        _number(vae[key], "vae." + key)
    model = cfg.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("model must be a mapping")
    if family == "dit":
        defaults = {"hidden_size": 256, "depth": 6, "num_heads": 8, "patch_size": 8}
    else:
        defaults = {"base_channels": 32, "channel_mults": [1, 2, 4]}
    if set(model) - set(defaults):
        raise ValueError(f"Unknown {family} model options: {sorted(set(model) - set(defaults))}")
    cfg["model"] = _merge(defaults, model)
    for key, value in cfg["model"].items():
        if key == "channel_mults":
            if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= 5:
                raise ValueError("channel_mults must have 2..5 entries")
            for item in value:
                _integer(item, "channel multiplier")
        else:
            _integer(value, "model." + key)
    if "base_channels" in cfg["model"]:
        _integer(cfg["model"]["base_channels"], "model.base_channels", 4)
    if family == "dit":
        m = cfg["model"]
        if m["hidden_size"] % m["num_heads"] or m["hidden_size"] % 4:
            raise ValueError("DiT hidden_size must be divisible by heads and 4")
    return cfg


def load_experiment(path: str | Path) -> dict:
    return validate_experiment(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def config_fingerprint(config: dict) -> str:
    """Resume allows a new device/workers/path, never changed training semantics."""
    canonical = copy.deepcopy(config)
    canonical.pop("output_dir", None)
    canonical["training"].pop("device", None)
    canonical["training"].pop("num_workers", None)
    canonical["data"].pop("processed", None)
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, allow_nan=False).encode()).hexdigest()


def resolve(root: str | Path, path: str | Path) -> Path:
    return (Path(root) / Path(path)).resolve()
